"""Calibrate CNN confidence on validation predictions and combine it with retrieval."""

import numpy as np


# Class order: normal, bacterial pneumonia, viral pneumonia, COVID-19.
CHECKPOINTS = {
    "d121_256": "densenet121",
    "d121_256_wd1e-3": "densenet121",
    "d121_224": "densenet121",
    "convnext_wd1e-5": "convnext_tiny",
    "convnext_delayed": "convnext_tiny",
    "d201_320": "densenet201",
    "convnext_256": "convnext_tiny",
    "effv2s_320": "efficientnet_v2_s",
    "d121_delayed": "densenet121",
    "effb3_320": "efficientnet_b3",
}
FLIP_MODELS = ("d121_256", "d121_256_wd1e-3", "d121_224")
QUANTILES = np.linspace(0, 1, 41)

# Each element specifies the two architectures and bias for a binary decision.
# The nodes are COVID-19 vs. other, normal vs. pneumonia, and bacterial vs. viral.
NODES = (
    ("densenet201", "efficientnet_v2_s", -0.4),
    ("densenet121", "efficientnet_v2_s", 0.0),
    ("convnext_tiny", "efficientnet_v2_s", -0.4),
)
# For each node: direction, two confidence-calibrated voters, weight, policy.
VOTES = (
    (),
    ((-1, "densenet201", "efficientnet_v2_s", 0.2, "abstain"),
     (1, "convnext_tiny", "d121_256_wd1e-3/none", 0.45, "agree")),
    ((-1, "d121_256/none", "convnext_256/none", 0.45, "uncertain"),
     (1, "d121_256_wd1e-3/none", "d121_224/none", 0.45, "abstain")),
)
# Current class, proposed class, two voters, minimum voter margin, update weight.
PAIR_VOTES = (
    (0, 1, "convnext_tiny", "densenet121", 0.25, 0.25),
    (1, 2, "convnext_256/none", "d121_delayed/none", 0.25, 0.55),
    (2, 1, "d121_224/none", "convnext_256/none", 1.7, 0.25),
)
# Current class, proposed class, two voters, maximum prior margin,
# minimum validation percentile, and agreement policy.
PERCENTILE_ROUNDS = (
    ((1, 2, "densenet121", "d121_224/none", 0.5, 0.15, "balanced"),
     (2, 1, "densenet201", "d121_256_wd1e-3/none", 1.15, 0.4, "one_abstains")),
    ((1, 2, "efficientnet_b3", "d121_256/none", 0.5, 0.15, "minimum"),
     (2, 1, "densenet201", "convnext_256/none", 0.5, 0.4, "balanced")),
)


def _softmax(logits):
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def _cnn_sources(cnn_views):
    required = {f"{model}/none" for model in CHECKPOINTS} | {f"{model}/hflip" for model in FLIP_MODELS}
    if set(cnn_views) != required:
        raise ValueError(f"Expected CNN views {sorted(required)}")
    sources = {}
    n = len(cnn_views["d121_256/none"])
    for name, values in cnn_views.items():
        p = np.asarray(values, dtype=np.float64)
        if (not n or p.shape != (n, 4) or not np.isfinite(p).all()
                or (p < 0).any() or not np.allclose(p.sum(axis=1), 1.0)):
            raise ValueError(f"Invalid four-class probabilities in {name}")
        sources[name] = p / p.sum(axis=1, keepdims=True)

    model_means = {}
    for model in CHECKPOINTS:
        # The hflip input itself averages the native and reflected predictions.
        views = [sources[f"{model}/none"]]
        if model in FLIP_MODELS:
            views.append(sources[f"{model}/hflip"])
        model_means[model] = np.mean(views, axis=0)
    architectures = sorted(set(CHECKPOINTS.values()))
    for architecture in architectures:
        members = [p for model, p in model_means.items() if CHECKPOINTS[model] == architecture]
        sources[architecture] = np.mean(members, axis=0)
    sources["architecture_mean"] = np.mean([sources[name] for name in architectures], axis=0)
    return sources


def _node_odds(p):
    positive = np.column_stack((p[:, 3], p[:, 0], p[:, 1]))
    negative = np.column_stack((p[:, :3].sum(1), p[:, 1:3].sum(1), p[:, 2]))
    return np.log(np.maximum(1e-8, positive)) - np.log(np.maximum(1e-8, negative))


def _pair_margin(p, current, proposed):
    return np.log(np.maximum(p[:, proposed], 1e-10)) - np.log(np.maximum(p[:, current], 1e-10))


def fit_calibration(cnn_views):
    """Fit confidence scales and signed margin percentiles on ordered validation rows.

    Values in cnn_views must be N-by-4 arrays for the same images in the same order.
    The returned state contains only distribution statistics and is JSON serializable.
    """
    sources = _cnn_sources(cnn_views)
    scale = {name: np.maximum(0.3, np.median(abs(_node_odds(p)), axis=0)).tolist()
             for name, p in sources.items()}
    profiles = {}
    for name, p in sources.items():
        margins = _pair_margin(p, 1, 2)
        sides = []
        for sign in (-1, 1):
            positive = sign * margins[sign * margins > 0]
            knots = (np.quantile(positive, QUANTILES) if len(positive) > 1
                     else np.linspace(0, 10, len(QUANTILES)))
            sides.append(knots.tolist())
        profiles[name] = sides
    return {"scale": scale, "subtype_percentiles": profiles}


def _cnn_prior(sources, calibration):
    # Binary decisions begin with raw pair means. Auxiliary votes use the
    # validation median scale of an equally weighted architecture ensemble.
    profile = calibration["scale"]
    common = np.asarray(profile["architecture_mean"])
    calibrated = {k: _node_odds(p) * common / np.asarray(profile[k]) for k, p in sources.items()}
    nodes = np.column_stack([_node_odds((sources[a] + sources[b]) / 2)[:, j] + offset
                             for j, (a, b, offset) in enumerate(NODES)])
    for j, votes in enumerate(VOTES):
        prior = nodes[:, j].copy()
        update = np.zeros_like(prior)
        for sign, first, second, weight, policy in votes:
            left = sign * calibrated[first][:, j]
            right = sign * calibrated[second][:, j]
            weak, strong = np.minimum(left, right), np.maximum(left, right)
            old = sign * prior
            if policy == "agree":
                accept = weak > 0.15
            elif policy == "abstain":
                accept = (weak > -0.6) & (strong > 1.0)
            else:  # uncertain
                accept = (old > -0.95) & (weak > 0)
            update += sign * weight * ((old <= 0) & accept) * (0.60 * strong + 0.40 * weak - old)
        nodes[:, j] += update
    covid, normal, bacteria = (1.0 / (1.0 + np.exp(-np.clip(nodes, -27, 27)))).T
    pneumonia = (1 - covid) * (1 - normal)
    return np.column_stack(((1 - covid) * normal, pneumonia * bacteria,
                            pneumonia * (1 - bacteria), covid))


def cnn_probabilities(cnn_views, calibration):
    """Apply the calibrated CNN ensemble before adding either retrieval opinion."""
    sources = _cnn_sources(cnn_views)
    prior = _cnn_prior(sources, calibration)
    log_prior = np.log(np.maximum(prior, 1e-12))
    logits = log_prior.copy()
    for current, proposed, first, second, margin, weight in PAIR_VOTES:
        left = _pair_margin(sources[first], current, proposed)
        right = _pair_margin(sources[second], current, proposed)
        active = (log_prior.argmax(1) == current) & (np.minimum(left, right) > margin)
        old = log_prior[:, proposed] - log_prior[:, current]
        delta = 0.5 * weight * active * (0.5 * (left + right) - old)
        logits[:, current] -= delta
        logits[:, proposed] += delta
    p = _softmax(logits)

    ranks = {}
    for name, source in sources.items():
        difference = _pair_margin(source, 1, 2)
        rank = np.zeros_like(difference)
        for sign, knots in zip((-1, 1), calibration["subtype_percentiles"][name], strict=True):
            side = sign * difference > 0
            rank[side] = sign * np.interp(sign * difference[side], knots, QUANTILES, left=0, right=1)
        ranks[name] = rank
    for rules in PERCENTILE_ROUNDS:
        logits = np.log(np.maximum(p, 1e-12))
        revised = logits.copy()
        winner = p.argmax(1)
        for current, proposed, first, second, gap, limit, policy in rules:
            sign = 1 if current == 1 else -1
            left, right = sign * ranks[first], sign * ranks[second]
            weak, strong = np.minimum(left, right), np.maximum(left, right)
            if policy == "balanced":
                support = (weak > 0) & ((weak + strong) * 0.5 > limit)
            elif policy == "minimum":
                support = weak > limit
            else:  # one_abstains
                favors_target = (sources[first].argmax(1) == proposed) | (sources[second].argmax(1) == proposed)
                support = (weak > -0.22) & (strong > limit + 0.18) & favors_target
            active = (winner == current) & (_pair_margin(p, proposed, current) < gap) & support
            confidence = np.maximum(0, (left[active] + right[active]) / 2)
            revised[active, proposed] = logits[active, current] + 0.05 + 0.55 * confidence
        p = _softmax(revised)
    return p


def _decision_margins(p):
    logits = np.log(np.clip(p, 1e-12, 1.0))
    return np.column_stack((logits[:, 3] - logits[:, :3].max(1),
                            logits[:, 0] - logits[:, 1:3].max(1),
                            logits[:, 1] - logits[:, 2]))


def _tree_probabilities(margins):
    bacteria = 0.5 * margins[:, 2]
    normal = abs(bacteria) + margins[:, 1]
    covid = np.maximum(normal, abs(bacteria)) + margins[:, 0]
    logits = np.column_stack((normal, bacteria, -bacteria, covid))
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    # A zero margin follows the positive branch, including tied COVID-19 scores.
    winner = np.where(margins[:, 0] >= 0, 3, np.where(margins[:, 1] >= 0, 0,
                                                       np.where(margins[:, 2] >= 0, 1, 2)))
    ties = np.flatnonzero(weights.argmax(1) != winner)
    weights[ties, winner[ties]] = np.nextafter(weights[ties].max(1), np.inf)
    return weights / weights.sum(axis=1, keepdims=True)


def _binary_log_odds(opinion):
    return np.log(np.clip(opinion, 1e-7, 1.0)) - np.log(np.clip(1.0 - opinion, 1e-7, 1.0))


def predict(cnn_views, calibration, retrieval_probabilities, retrieval_subtype, specialist_subtype):
    """Return N-by-4 tree probabilities for aligned CNN and RAD-DINO predictions.

    The two subtype inputs are P(bacterial | bacterial or viral). The first comes
    from four-class retrieval and the second from the subtype-specific reader.
    """
    cnn = cnn_probabilities(cnn_views, calibration)
    n = len(cnn)
    four = np.asarray(retrieval_probabilities)
    general = np.asarray(retrieval_subtype)
    specialist = np.asarray(specialist_subtype)
    if four.shape != (n, 4) or general.shape != (n,) or specialist.shape != (n,):
        raise ValueError("CNN and retrieval predictions must share the same row order and length")
    for array in (four, general, specialist):
        if not np.isfinite(array).all() or (array < 0).any() or (array > 1).any():
            raise ValueError("Retrieval probabilities must be finite and in [0, 1]")
    if not np.allclose(four.sum(1), 1, atol=2e-5):
        raise ValueError("Four-class retrieval probabilities must sum to one")

    margins = _decision_margins(cnn)
    opinion = _binary_log_odds(general)
    prior = margins[:, 2].copy()
    trusted = (1 / (1 + np.exp(-abs(opinion)))) >= 0.75
    for sign, weight in ((-1, 0.75), (1, 0.30)):
        active = (sign * prior <= 0) & (sign * opinion > 0) & trusted
        margins[:, 2] += active * weight * (opinion - prior)

    logits = np.log(np.clip(_tree_probabilities(margins), 1e-12, 1.0))
    reader = np.log(np.clip(four, 1e-12, 1.0))
    prior = logits[:, 1] - logits[:, 2]
    opinion = reader[:, 1] - reader[:, 2]
    active = (logits.argmax(1) == 1) & (opinion < 0) & (reader.argmax(1) == 2)
    adjusted = 0.70 * prior + 0.30 * opinion
    logits[active, 2] = logits[active, 1] - adjusted[active]
    if np.any(active):
        margins[active] = _decision_margins(_softmax(logits[active]))

    margins = _decision_margins(_tree_probabilities(margins))
    prior = margins[:, 2].copy()
    opinion = _binary_log_odds(specialist)
    active = (prior <= 0) & (opinion > 0) & (abs(opinion) > abs(prior) + 0.5)
    margins[:, 2] += active * 0.5 * (opinion - prior)
    return _tree_probabilities(margins)
