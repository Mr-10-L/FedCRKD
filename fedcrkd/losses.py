"""RPKR and CGRA losses. Every KL is teacher-to-receiver.

NCKD here includes the teacher's non-target probability mass. Thus TCKD
plus natural NCKD equals full-distribution KL, up to numerical clamping.
RPKR additionally weights its selected NCKD by gamma (default: 2).
"""

import math

import torch
import torch.nn.functional as F


def _validate(student, teacher, labels, temperature):
    if student.ndim != 2 or student.shape != teacher.shape:
        raise ValueError("Logits must have the same [batch, classes] shape.")
    if student.shape[0] == 0 or student.shape[1] < 2:
        raise ValueError("Use a nonempty batch and at least two classes.")
    if labels.ndim != 1 or labels.shape[0] != student.shape[0]:
        raise ValueError("Labels must have shape [batch].")
    if labels.dtype != torch.long:
        raise ValueError("Labels must use torch.long.")
    if student.device != teacher.device or labels.device != student.device:
        raise ValueError("Logits and labels must be on the same device.")
    if not math.isfinite(float(temperature)) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive.")
    if bool(((labels < 0) | (labels >= student.shape[1])).any()):
        raise ValueError("Labels must index the class dimension.")


def _target_probability(logits, labels, temperature):
    return F.softmax(logits / temperature, dim=1).gather(
        1, labels[:, None]
    ).squeeze(1)


def _non_target_mask(logits, labels):
    mask = torch.ones_like(logits, dtype=torch.bool)
    mask.scatter_(1, labels[:, None], False)
    return mask


def tckd(student_logits, teacher_logits, labels, temperature=1.0):
    """Per-sample KL of [p(true class), 1 - p(true class)]."""
    _validate(student_logits, teacher_logits, labels, temperature)
    teacher_target = _target_probability(
        teacher_logits.detach(), labels, temperature
    )[:, None]
    student_target = _target_probability(
        student_logits, labels, temperature
    )[:, None]
    teacher_binary = torch.cat((teacher_target, 1 - teacher_target), dim=1)
    student_binary = torch.cat((student_target, 1 - student_target), dim=1)
    return F.kl_div(
        student_binary.clamp_min(1e-12).log(), teacher_binary,
        reduction="none",
    ).sum(1) * temperature**2


def natural_nckd(student_logits, teacher_logits, labels, temperature=1.0):
    """Per-sample conditional non-target KL times teacher non-target mass."""
    _validate(student_logits, teacher_logits, labels, temperature)
    teacher = teacher_logits.detach()
    mask = _non_target_mask(teacher, labels)
    minimum = torch.finfo(student_logits.dtype).min
    teacher_q = F.softmax(
        (teacher / temperature).masked_fill(~mask, minimum), dim=1
    )
    teacher_q = torch.where(mask, teacher_q, torch.zeros_like(teacher_q))
    student_log_q = F.log_softmax(
        (student_logits / temperature).masked_fill(~mask, minimum), dim=1
    )
    terms = teacher_q * (teacher_q.clamp_min(1e-12).log() - student_log_q)
    conditional = torch.where(mask, terms, torch.zeros_like(terms)).sum(1)
    mass = 1 - _target_probability(teacher, labels, temperature)
    return mass * conditional * temperature**2


def rpkr_terms(private_logits, local_global_logits, labels, temperature=1.0):
    """Return per-sample TCKD, refined NCKD and one-based true-class ranks.

    Rank 1: retain natural NCKD.
    Rank 2: exclude the incorrect top-1 class from both non-target
    distributions, then renormalize and weight by the retained teacher mass.
    Rank >= 3: reject NCKD only. All samples retain CE and full TCKD.
    Non-target ties count ahead of the true class, as in the training code.
    """
    _validate(private_logits, local_global_logits, labels, temperature)
    teacher = local_global_logits.detach()
    non_target = _non_target_mask(teacher, labels)
    true_logits = teacher.gather(1, labels[:, None])
    ranks = 1 + ((teacher >= true_logits) & non_target).sum(1)
    mild = ranks.eq(2)
    top_mask = torch.zeros_like(non_target)
    top_mask.scatter_(1, teacher.argmax(1)[:, None], True)
    retained = non_target & ~(top_mask & mild[:, None])
    probability = F.softmax(teacher / temperature, dim=1)
    retained_mass = torch.where(
        retained, probability, torch.zeros_like(probability)
    ).sum(1)
    top_mass = probability.gather(1, teacher.argmax(1)[:, None]).squeeze(1)
    valid_mild = (mild & retained.any(1) & retained_mass.gt(1e-12)
                  & (1 - top_mass).gt(1e-12))
    teacher_q = torch.where(
        retained, probability / retained_mass[:, None].clamp_min(1e-12),
        torch.zeros_like(probability),
    )
    minimum = torch.finfo(private_logits.dtype).min
    student_log_q = F.log_softmax(
        (private_logits / temperature).masked_fill(~retained, minimum), dim=1
    )
    terms = teacher_q * (teacher_q.clamp_min(1e-12).log() - student_log_q)
    conditional = torch.where(retained, terms, torch.zeros_like(terms)).sum(1)
    refined = retained_mass * conditional * temperature**2
    refined = refined * valid_mild.to(refined.dtype)
    full = natural_nckd(private_logits, teacher, labels, temperature)
    selected = torch.where(ranks.eq(1), full, refined)
    return tckd(private_logits, teacher, labels, temperature), selected, ranks


def rpkr_loss(private_logits, local_global_logits, labels,
              temperature=1.0, mu=0.5, gamma=2.0):
    """Private objective: mu*CE + (1-mu)*(TCKD + gamma*refined NCKD)."""
    if not 0 <= mu <= 1 or not math.isfinite(gamma) or gamma < 0:
        raise ValueError("Require mu in [0,1] and finite nonnegative gamma.")
    target, non_target, ranks = rpkr_terms(
        private_logits, local_global_logits, labels, temperature
    )
    ce = F.cross_entropy(private_logits, labels)
    loss = mu * ce + (1 - mu) * (target + gamma * non_target).mean()
    return {"loss": loss, "ce": ce, "tckd": target.mean(),
            "refined_nckd": non_target.mean(), "ranks": ranks}


def cgra_loss(local_global_logits, private_logits, frozen_round_start_logits,
              labels, temperature=1.0, beta=0.5, anchor_weight=0.1):
    """Local global objective with current private KD and frozen global NCKD.

    beta*CE + (1-beta)*(full KD from private + anchor_weight*anchor NCKD).
    There is no correctness gate or warm-up on the frozen reference term.
    Both teacher inputs are detached; only local_global_logits is updated.
    """
    if not 0 <= beta <= 1 or not math.isfinite(anchor_weight) or anchor_weight < 0:
        raise ValueError("Require beta in [0,1] and nonnegative anchor weight.")
    target = tckd(local_global_logits, private_logits, labels, temperature)
    non_target = natural_nckd(
        local_global_logits, private_logits, labels, temperature
    )
    anchor = natural_nckd(
        local_global_logits, frozen_round_start_logits, labels, temperature
    )
    full = (target + non_target).mean()
    ce = F.cross_entropy(local_global_logits, labels)
    loss = beta * ce + (1 - beta) * (full + anchor_weight * anchor.mean())
    return {"loss": loss, "ce": ce, "full_kd": full,
            "anchor_nckd": anchor.mean()}
