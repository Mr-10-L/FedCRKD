"""Minimal integration helpers; not a federated training framework."""

import copy

import torch

from .losses import cgra_loss, rpkr_loss


def freeze_round_start(aggregated_global_model):
    """Call once per round, BEFORE local CE and mutual-learning updates.

    Start the trainable local global model from the same server state.
    Keep the returned reference unchanged until the next round.
    """
    reference = copy.deepcopy(aggregated_global_model)
    reference.requires_grad_(False)
    reference.eval()
    return reference


def mutual_step(private_model, local_global_model, frozen_round_start_model,
                private_optimizer, global_optimizer, inputs, labels,
                temperature=1.0, mu=0.5, beta=0.5, gamma=2.0,
                anchor_weight=0.1, grad_clip=10.0):
    """One mutual-learning batch with separate model/optimizer parameters.

    Both trainable predictions are obtained BEFORE either model is updated.
    The frozen reference must have been created at the start of the round,
    not at each batch. The caller controls train/eval modes of trainable models.
    """
    if any(p.requires_grad for p in frozen_round_start_model.parameters()):
        raise ValueError("The round-start model must have frozen parameters.")
    if any(module.training for module in frozen_round_start_model.modules()):
        raise ValueError("The frozen round-start model must stay in eval mode.")
    private_logits = private_model(inputs)
    global_logits = local_global_model(inputs)
    with torch.no_grad():
        reference_logits = frozen_round_start_model(inputs)
    private = rpkr_loss(
        private_logits, global_logits, labels, temperature, mu, gamma
    )
    global_terms = cgra_loss(
        global_logits, private_logits, reference_logits, labels,
        temperature, beta, anchor_weight,
    )
    private_optimizer.zero_grad(set_to_none=True)
    global_optimizer.zero_grad(set_to_none=True)
    private["loss"].backward()
    global_terms["loss"].backward()
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(private_model.parameters(), grad_clip)
        torch.nn.utils.clip_grad_norm_(local_global_model.parameters(), grad_clip)
    private_optimizer.step()
    global_optimizer.step()
    return {"private_loss": private["loss"].detach().item(),
            "global_loss": global_terms["loss"].detach().item(),
            "anchor_nckd": global_terms["anchor_nckd"].detach().item()}
