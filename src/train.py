"""CPU FedAvg starter: python train.py --data .. --out run_seed0

Student extension points: FedAvgClient.fit(), FedAvgServer.aggregate(), and
TorchMessageCodec.encode/decode(). Keep runner scheduling/accounting instructor-owned.
"""
import argparse
import hashlib
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import platform
import time
from xml.parsers.expat import model
import numpy as np
import torch
from torch import nn
from communication import MessageSizeMeter, TorchMessageCodec, Int8MessageCodec, Int4MessageCodec
from tracker import RunTracker, atomic_json

class ActivityMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(561, 32), nn.ReLU(), nn.Linear(32, 6))

    def forward(self, x):
        return self.net(x)

@dataclass
class Config:
    seed: int = 0
    rounds: int = 40
    clients_per_round: int = 5
    batch_size: int = 64
    local_work_mode: str = 'one_epoch'
    work_fraction: float = 1.0
    lr: float = .03
    optimizer: str = "sgd"
    budget_bytes: int = 4 * 1024**2
    threads: int = 1
    local_epochs: int = 1
    codec: str = "fp32"
    aggregation: str = "uniform"

class FedAvgClient:
    def __init__(self, client_id, x, y, config):
        self.client_id = int(client_id)
        self.x, self.y, self.config = x, y, config
        self.generator = torch.Generator().manual_seed(config.seed * 100000 + self.client_id)

    def fit(self, received_state, example_budget):
        """Train up to a per-participation cap, including a partial final epoch.

        Every repeated example counts again. Changing batch size does not change
        the allowance. Default FedAvg uses exactly one complete epoch.
        Allowance mode optionally uses work_fraction of the phone allowance.
        """
        if not isinstance(example_budget, int) or example_budget < 0:
            raise ValueError('example_budget must be a nonnegative integer')
        if self.config.local_work_mode == 'allowance':
            target = int(example_budget * self.config.work_fraction)
        else:
            target = min(len(self.y) * self.config.local_epochs, example_budget)
        if target > example_budget:
            raise ValueError('One epoch exceeds this phone allowance')
        model = ActivityMLP()
        model.load_state_dict(received_state)
        model.train()
        #optimizer = torch.optim.SGD(model.parameters(), lr=self.config.lr)

        if self.config.optimizer == "sgd":
            optimizer = torch.optim.SGD(model.parameters(), lr=self.config.lr)
        elif self.config.optimizer == "adam":
            optimizer = torch.optim.Adam(model.parameters(), lr=self.config.lr)
        else:
            raise ValueError(f"Unknown optimizer: {self.config.optimizer}")
        
        steps = examples = 0
        while examples < target:
            order = torch.randperm(len(self.y), generator=self.generator)
            for indices in order.split(self.config.batch_size):
                indices = indices[:target - examples]
                if not len(indices): break
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(self.x[indices]), self.y[indices])
                loss.backward()
                optimizer.step()
                steps += 1; examples += len(indices)
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, steps, examples

class FedAvgServer:
    def __init__(self, aggregation="uniform"):
        self.aggregation = aggregation

    def aggregate(self, updates):
        if self.aggregation == "uniform":
            return {k: sum(m["model"][k] for m in updates) / len(updates)
                    for k in updates[0]["model"]}
        total = sum(m["num_examples"] for m in updates)
        return {k: sum(m["model"][k] * (m["num_examples"] / total) for m in updates)
                for k in updates[0]["model"]}


@torch.no_grad()
def evaluate(model, split):
    """Read-only simulator diagnostics; never used for gradient updates.

    This privileged evaluator is outside the training communication budget.
    Real distributed metric aggregation would need its own metered messages.
    """
    model.eval()
    loss = 0.; predictions = []
    for x, y in zip(split['x'].split(1024), split['y'].split(1024)):
        logits = model(x)
        loss += nn.functional.cross_entropy(logits, y, reduction='sum').item()
        predictions.append(logits.argmax(1))
    correct = torch.cat(predictions).eq(split['y'])
    clients = split['client_id']
    return {'loss': loss / len(correct), 'accuracy': correct.float().mean().item(),
            'client_mean_accuracy': float(np.mean([correct[clients == c].float().mean().item()
                                                   for c in torch.unique(clients)]))}

def load_split(path):
    with np.load(path, allow_pickle=False) as z:
        return {'x': torch.from_numpy(z['x'].astype(np.float32)),
                'y': torch.from_numpy(z['y'].astype(np.int64)),
                'client_id': torch.from_numpy(z['client_id'].astype(np.int64))}

@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(batch).argmax(1) for batch in x.split(1024)]).numpy()

def run(data, out, config, fractions=(.25, .5, 1.)):
    if (not 1 <= config.batch_size <= 64
        or config.local_work_mode not in ('one_epoch', 'allowance')
        or not 0 < config.work_fraction <= 1 or config.lr <= 0 or config.threads < 1
        or not 1 <= config.rounds <= 40 or config.local_epochs < 1
        or not 0 <= config.budget_bytes <= 4 * 1024**2 or config.clients_per_round != 5):
        raise ValueError('Invalid smartphone config: rounds<=40, batch<=64, work_fraction in (0,1], budget<=4 MiB, five clients')
    start = time.perf_counter()
    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(True)
    train = load_split(data / 'train.npz'); validation = load_split(data / 'validation.npz')
    client_ids = torch.unique(train['client_id']).tolist()
    if config.clients_per_round > len(client_ids): raise ValueError('Too few clients')
    clients = {}
    for client_id in client_ids:
        mask = train['client_id'] == client_id
        clients[client_id] = FedAvgClient(client_id, train['x'][mask], train['y'][mask], config)
    model = ActivityMLP(); server = FedAvgServer(config.aggregation)
    codec = {"fp32": TorchMessageCodec, "int8": Int8MessageCodec, "int4": Int4MessageCodec}[config.codec]()
    scenario_path = data / 'smartphone_scenario.json'
    scenario = json.loads(scenario_path.read_text())
    scenario_hash = hashlib.sha256(scenario_path.read_bytes()).hexdigest()
    if set(scenario['profiles']) != {str(c) for c in client_ids}:
        raise ValueError('Scenario must cover every training client exactly')
    if len(scenario['schedule']) < config.rounds:
        raise ValueError('Fixed schedule too short')
    for row in scenario['schedule']:
        if len(row) != 5 or len(set(row)) != 5 or not set(row) <= set(client_ids):
            raise ValueError('Invalid five-client schedule')
    caps = {'low': 400, 'medium': 700, 'high': 1750}
    for profile in scenario['profiles'].values():
        if profile['example_budget_per_participation'] != caps[profile['tier']]:
            raise ValueError('Invalid phone allowance')
    environment = {'python': platform.python_version(), 'torch': str(torch.__version__),
                   'numpy': np.__version__, 'platform': platform.platform(), 'device': 'cpu'}
    tracker = RunTracker(out, {'algorithm': 'FedAvg', **asdict(config), 'environment': environment,
                              'checkpoint_fractions': list(fractions), 'scenario': scenario, 'scenario_sha256': scenario_hash}, config.budget_bytes, fractions)
    meter = MessageSizeMeter(config.budget_bytes, out / 'messages.jsonl')
    compute_log = out / 'client_compute.jsonl'
    compute_log.write_text('')
    per_client = {str(c): {'participations': 0, 'examples_processed': 0, 'local_steps': 0} for c in client_ids}
    total_steps = total_examples = 0

    def record(round_id, selected):
        row = {'round': round_id, 'communication_bytes': meter.total_bytes,
               'upload_bytes': meter.by_direction['upload'], 'download_bytes': meter.by_direction['download'],
               'message_count': meter.message_count, 'local_steps': total_steps,
               'examples_processed': total_examples, 'elapsed_seconds': time.perf_counter() - start,
               'local_epochs': config.local_epochs,
               'selected_clients': json.dumps([int(c) for c in selected])}
        for name, split in [('train', train), ('validation', validation)]:
            row.update({f'{name}_{k}': v for k, v in evaluate(model, split).items()})
        row['elapsed_seconds'] = time.perf_counter() - start
        tracker.record_round(model, row)

    record(0, [])
    stop_reason = 'max_rounds'
    for round_id in range(1, config.rounds + 1):
        selected = scenario['schedule'][round_id - 1]
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        download = codec.encode({'model': state})
        # Exact for this fixed-shape codec: tensor values do not change wire length.
        # A variable-length codec needs a conservative bound or a reservation protocol.
        upload_sizes = [len(codec.encode({'model': state, 'num_examples': len(clients[c].y)})) for c in selected]
        round_bytes = len(download) * len(selected) + sum(upload_sizes)
        if not meter.can_afford(round_bytes):
            stop_reason = 'communication_budget'; break
        updates = []
        for client_id, expected_size in zip(selected, upload_sizes):
            received = codec.decode(meter.send(download, direction='download', client_id=client_id, round_id=round_id))
            profile = scenario['profiles'][str(client_id)]
            allowance = profile['example_budget_per_participation']
            updated, steps, examples = clients[client_id].fit(received['model'], allowance)
            if not 0 <= examples <= allowance:
                raise RuntimeError('Client exceeded example allowance')
            stats = per_client[str(client_id)]
            stats['participations'] += 1; stats['examples_processed'] += examples; stats['local_steps'] += steps
            with compute_log.open('a') as f:
                f.write(json.dumps({'round': round_id, 'client_id': client_id, 'tier': profile['tier'],
                    'allowance': allowance, 'examples_processed': examples, 'local_steps': steps}) + '\n')
            total_steps += steps; total_examples += examples
            upload = codec.encode({'model': updated, 'num_examples': len(clients[client_id].y)})
            if len(upload) != expected_size:
                raise RuntimeError('Codec length changed: replace fixed-size round preflight before using this codec')
            updates.append(codec.decode(meter.send(upload, direction='upload', client_id=client_id, round_id=round_id)))
        model.load_state_dict(server.aggregate(updates))
        record(round_id, selected)
    result = tracker.finish(meter, stop_reason, time.perf_counter() - start)
    # Generate independent predictions at EVERY saved communication checkpoint.
    # Test labels never enter this program; export cannot change the trained models.
    with np.load(data / 'test.npz', allow_pickle=False) as test:
        x_test = torch.from_numpy(test['x'].astype(np.float32)); test_ids = test['id']
    for name, checkpoint in result['checkpoints'].items():
        saved = torch.load(out / checkpoint['file'], map_location='cpu', weights_only=True)
        model.load_state_dict(saved['model_state_dict'])
        prediction_file = f'submission_{name}.csv'
        np.savetxt(out / prediction_file, np.c_[test_ids, predict(model, x_test)],
                   fmt='%d', delimiter=',', header='id,activity', comments='')
        checkpoint['submission_file'] = prediction_file
    (out / 'submission.csv').write_bytes((out / 'submission_final.csv').read_bytes())
    result['per_client_compute'] = per_client
    result['scenario_sha256'] = scenario_hash
    result['elapsed_seconds'] = time.perf_counter() - start
    atomic_json(out / 'checkpoints.json', result['checkpoints'])
    atomic_json(out / 'summary.json', result)
    print(json.dumps({'out': str(out), 'stop_reason': stop_reason,
                      'seconds': result['elapsed_seconds'], 'bytes': meter.total_bytes,
                      'validation_accuracy': result['final_metrics']['validation_accuracy']}, indent=2))
    return result

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--rounds', type=int, default=40)
    parser.add_argument('--budget-bytes', type=int, default=4 * 1024**2)
    parser.add_argument('--local-work-mode', choices=['one_epoch', 'allowance'], default='one_epoch')
    parser.add_argument('--work-fraction', type=float, default=1.0)
    parser.add_argument('--local-epochs', type=int, default=1)
    parser.add_argument('--codec', choices=['fp32', 'int8', 'int4'], default='fp32')
    parser.add_argument('--aggregation', choices=['uniform', 'sample'], default='uniform')
    parser.add_argument("--optimizer", choices=["sgd", "adam"], default="sgd")
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--batch-size", type=int, default=64)
    
    args = parser.parse_args()
    run(args.data, args.out, Config(seed=args.seed, codec=args.codec, aggregation=args.aggregation, rounds=args.rounds,
        budget_bytes=args.budget_bytes, local_work_mode=args.local_work_mode, work_fraction=args.work_fraction, local_epochs=args.local_epochs,
        optimizer=args.optimizer, 
        lr=args.lr,
        batch_size=args.batch_size,))
