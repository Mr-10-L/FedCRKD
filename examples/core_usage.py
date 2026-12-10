"""Run from the repository root: python -m examples.core_usage."""

import copy

import torch
from torch import nn

from fedcrkd import freeze_round_start, mutual_step


def main():
    torch.manual_seed(0)
    # Toy networks and synthetic data ONLY, not the paper's CNN benchmarks.
    private = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 4))
    aggregated_global = nn.Linear(8, 4)
    local_global = copy.deepcopy(aggregated_global)
    frozen = freeze_round_start(aggregated_global)
    private_optimizer = torch.optim.SGD(private.parameters(), lr=0.01, momentum=0.9)
    global_optimizer = torch.optim.SGD(local_global.parameters(), lr=0.01, momentum=0.9)
    inputs, labels = torch.randn(16, 8), torch.randint(0, 4, (16,))
    frozen_before = {k: v.clone() for k, v in frozen.state_dict().items()}

    # Demonstrate a CE warm-up update. Freeze the reference BEFORE this step.
    for model, optimizer in ((private, private_optimizer),
                             (local_global, global_optimizer)):
        optimizer.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(inputs), labels).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
    metrics = mutual_step(
        private, local_global, frozen, private_optimizer, global_optimizer,
        inputs, labels,
    )
    assert all(torch.equal(value, frozen_before[key])
               for key, value in frozen.state_dict().items())
    print(metrics)
    print("Core API smoke example completed; this is not a benchmark result.")


if __name__ == "__main__":
    main()
