"""The batched hit-grouping path reproduces the per-event reference implementation."""

import types
from types import SimpleNamespace

import pytest
import torch

from mlpf.conf import SetDecoderConfig, Y_FEATURES
from mlpf.data.full_targets import LABEL_FEATURES
from mlpf.model.set_decoder import ParticleSetDecoder
from mlpf.model.set_losses import hit_grouping_loss
from mlpf.model.tracker_momentum_readout import pool_hit_associations
from tests.reference_hit_grouping import (
    legacy_angular_grid_summary,
    legacy_group_hits,
    legacy_hit_grouping_loss,
    legacy_input_conditioned_queries,
    legacy_pool_hit_associations,
)

EMBEDDING_DIM = 16
EXACT = dict(rtol=0, atol=0)
TIGHT = dict(rtol=1e-5, atol=1e-6)
# Parameter gradients sum over events and slots in a different order.
GRAD = dict(rtol=1e-4, atol=1e-5)


def make_events(lengths, num_elements=None, seed=0, tracker_fraction=0.4, quantized=True):
    """Padded raw-hit features with variable event sizes; ``quantized`` makes tied grid ranks common."""
    generator = torch.Generator().manual_seed(seed)
    num_elements = num_elements or max(max(lengths), 1)
    batch_size = len(lengths)
    features = torch.zeros(batch_size, num_elements, 15)
    mask = torch.zeros(batch_size, num_elements, dtype=torch.bool)
    for event, length in enumerate(lengths):
        mask[event, :length] = True
    tracker = torch.rand(batch_size, num_elements, generator=generator) < tracker_fraction
    features[..., 0] = torch.where(tracker, 1.0, 2.0)
    eta = torch.randn(batch_size, num_elements, generator=generator) * 1.5
    phi = (torch.rand(batch_size, num_elements, generator=generator) * 2 - 1) * torch.pi
    if quantized:
        # Clustered directions produce many cells with equal occupancy.
        eta = torch.round(eta * 4) / 4
        phi = torch.round(phi * 4) / 4
    features[..., 1] = torch.where(tracker, torch.rand(batch_size, num_elements, generator=generator) * 5, 0.0)
    features[..., 2] = eta
    features[..., 3] = torch.sin(phi)
    features[..., 4] = torch.cos(phi)
    energy = torch.rand(batch_size, num_elements, generator=generator) * 3
    features[..., 5] = torch.where(tracker, 0.0, torch.round(energy * 2) / 2 if quantized else energy)
    radius = torch.where(tracker, torch.rand(batch_size, num_elements, generator=generator) * 1500 + 20, 2000.0)
    if quantized:
        radius = torch.round(radius / 100) * 100
    features[..., 6] = radius * torch.cos(phi)
    features[..., 7] = radius * torch.sin(phi)
    features[..., 8] = radius * torch.sinh(eta)
    # Padding keeps arbitrary values, as a packed batch may.
    features = torch.where(mask[..., None], features, torch.randn(features.shape, generator=generator))
    memory = torch.randn(batch_size, num_elements, EMBEDDING_DIM, generator=generator)
    return memory, mask, features


def make_decoder(seed=0, **overrides):
    torch.manual_seed(seed)
    settings = dict(
        num_slots=12,
        num_layers=2,
        num_heads=2,
        query_init="input-conditioned",
        proposal_mode="grid-diverse",
        use_aggregate_anchors=True,
        attention_mode="global-sdpa",
        tracker_query_fraction=0.6,
        hit_grouping=True,
        hit_grouping_chunk_size=7,
        tracker_momentum_readout=True,
    )
    settings.update(overrides)
    decoder = ParticleSetDecoder(EMBEDDING_DIM, 6, SetDecoderConfig(**settings))
    # Move past zero-initialized projections so every path carries gradient.
    for module in [decoder.hit_grouping_projection, getattr(decoder, "tracker_group_projection", None)]:
        if module is not None:
            torch.nn.init.normal_(module.weight, std=0.1)
    if decoder.tracker_momentum_readout:
        torch.nn.init.normal_(decoder.tracker_momentum_head.output.weight, std=0.1)
    return decoder


def flatten(outputs):
    if isinstance(outputs, torch.Tensor):
        return [outputs]
    if outputs is None:
        return []
    return [tensor for item in outputs for tensor in flatten(item)]


def run(fn, decoder, memory, *args):
    """Outputs and gradients of a fixed random functional of all floating outputs."""
    decoder.zero_grad(set_to_none=True)
    memory = memory.clone().requires_grad_()
    outputs = flatten(fn(memory, *args))
    generator = torch.Generator().manual_seed(123)
    objective = sum((tensor.float() * torch.randn(tensor.shape, generator=generator)).sum() for tensor in outputs if tensor.is_floating_point())
    inputs = [memory] + [parameter for parameter in decoder.parameters()]
    gradients = torch.autograd.grad(objective, inputs, allow_unused=True)
    return [tensor.detach() for tensor in outputs], gradients


def assert_equivalent(reference, actual, outputs_tolerance=TIGHT, grad_tolerance=GRAD):
    (ref_outputs, ref_grads), (new_outputs, new_grads) = reference, actual
    assert len(ref_outputs) == len(new_outputs)
    for expected, value in zip(ref_outputs, new_outputs):
        assert expected.dtype == value.dtype and expected.shape == value.shape
        torch.testing.assert_close(value, expected, **outputs_tolerance)
    for expected, value in zip(ref_grads, new_grads):
        assert (expected is None) == (value is None)
        if expected is not None:
            torch.testing.assert_close(value, expected, **grad_tolerance)


LENGTHS = [
    [23, 0, 5, 40],  # an empty event and fewer hits than slots
    [3, 1, 2],  # every event needs the fallback stage
    [64, 64, 17, 64, 0, 33],
]


@pytest.mark.parametrize("lengths", LENGTHS)
@pytest.mark.parametrize("grid_size", [0.1, 0.5, 1e-3])
def test_batched_angular_grid_summary_is_bitwise_per_event(lengths, grid_size):
    # grid_size=1e-3 exercises the compacted-cell (torch.unique) path.
    _, mask, features = make_events(lengths, seed=len(lengths))
    summaries, ranks, representatives = ParticleSetDecoder._batched_angular_grid_summary(features, mask, grid_size)
    for event in range(len(lengths)):
        expected = legacy_angular_grid_summary(features[event], mask[event], grid_size)
        for value, reference in zip((summaries[event], ranks[event], representatives[event]), expected):
            torch.testing.assert_close(value, reference, **EXACT)


QUERY_CONFIGS = [
    dict(),
    dict(use_aggregate_anchors=False),
    dict(proposal_mode="topk", use_aggregate_anchors=False),
    dict(proposal_mode="topk", use_aggregate_anchors=True, aggregate_grid_size=0.3),
    dict(aggregate_grid_size=0.25),
    dict(num_slots=40, tracker_query_fraction=0.2),
    dict(num_slots=3, tracker_query_fraction=1.0),
]


@pytest.mark.parametrize("overrides", QUERY_CONFIGS)
@pytest.mark.parametrize("lengths", LENGTHS)
def test_input_conditioned_queries_match_reference(overrides, lengths):
    decoder = make_decoder(**overrides)
    memory, mask, features = make_events(lengths, seed=7)
    reference = run(lambda m: legacy_input_conditioned_queries(decoder, m, mask, features), decoder, memory)
    actual = run(lambda m: decoder._input_conditioned_queries(m, mask, features), decoder, memory)
    assert_equivalent(reference, actual)
    # Slot selection is identical, including the seeding order.
    for expected, value in zip(reference[0], actual[0]):
        if expected.dtype == torch.bool:
            torch.testing.assert_close(value, expected, **EXACT)


GROUP_CONFIGS = [
    dict(),
    dict(tracker_momentum_readout=False),
    dict(tracker_group_readout=True, tracker_momentum_readout=False),
    dict(tracker_group_readout=True, tracker_fit_correction=True, tracker_momentum_readout=False),
    dict(hit_grouping_chunk_size=1024),
    dict(hit_grouping_chunk_size=1),
    dict(hit_grouping_sparse=True, hit_grouping_topk=3),
    dict(hit_grouping_sparse=True, tracker_momentum_readout=False),
]


@pytest.mark.parametrize("overrides", GROUP_CONFIGS)
@pytest.mark.parametrize("lengths", LENGTHS)
def test_group_hits_match_reference(overrides, lengths):
    decoder = make_decoder(**overrides)
    memory, mask, features = make_events(lengths, seed=11)
    slots = decoder.queries.expand(len(lengths), -1, -1) + torch.randn(len(lengths), decoder.num_slots, EMBEDDING_DIM)
    reference = run(lambda m: legacy_group_hits(decoder, slots, m, mask, features), decoder, memory)
    actual = run(lambda m: decoder._group_hits(slots, m, mask, features), decoder, memory)
    assert_equivalent(reference, actual)


@pytest.mark.parametrize("tracker_summary", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 5, 1000])
@pytest.mark.parametrize("lengths", LENGTHS)
def test_hard_pooling_matches_reference(tracker_summary, chunk_size, lengths):
    memory, mask, features = make_events(lengths, seed=3)
    generator = torch.Generator().manual_seed(5)
    batch_size, num_elements = mask.shape
    grouping = [
        torch.nn.functional.normalize(torch.randn(batch_size, num_elements, 8, generator=generator), dim=-1),
        torch.nn.functional.normalize(torch.randn(batch_size, 6, 8, generator=generator), dim=-1),
        torch.randn(batch_size, num_elements, 1, generator=generator),
    ]

    def evaluate(pool):
        tensors = [memory.clone().requires_grad_()] + [value.clone().requires_grad_() for value in grouping]
        outputs = [
            value
            for value in pool(tensors[0], mask, features, tuple(tensors[1:]), 6, chunk_size, 4, 1.0, False, tracker_summary)
            if value is not None
        ]
        objective = sum((value * torch.linspace(-1, 1, value.numel()).view_as(value)).sum() for value in outputs)
        return [value.detach() for value in outputs], torch.autograd.grad(objective, tensors)

    reference, actual = evaluate(legacy_pool_hit_associations), evaluate(pool_hit_associations)
    for expected, value in zip(reference[0], actual[0]):
        torch.testing.assert_close(value, expected, **EXACT)
    for expected, value in zip(reference[1], actual[1]):
        torch.testing.assert_close(value, expected, **EXACT)


def make_loss_batch(lengths, num_targets, seed=0, with_origins=False):
    generator = torch.Generator().manual_seed(seed)
    _, mask, features = make_events(lengths, seed=seed)
    batch_size, num_elements = mask.shape
    pn_index = Y_FEATURES.index("particle_number")
    ytarget = torch.zeros(batch_size, num_elements, len(Y_FEATURES))
    ytarget_set = torch.zeros(batch_size, max(num_targets), len(Y_FEATURES))
    target_mask = torch.zeros(batch_size, max(num_targets), dtype=torch.bool)
    matches = []
    for event, count in enumerate(num_targets):
        target_mask[event, :count] = True
        # Unique, non-contiguous particle numbers; some targets own no hits.
        numbers = torch.randperm(5 * count + 5, generator=generator)[:count] + 1
        ytarget_set[event, :count, pn_index] = numbers.float()
        ytarget_set[event, :count, 0] = torch.randint(1, 6, (count,), generator=generator).float()
        choices = torch.cat([numbers, torch.zeros(2), torch.tensor([999.0])])
        ytarget[event, :, pn_index] = choices[torch.randint(len(choices), (num_elements,), generator=generator)]
        matched = torch.randperm(count, generator=generator)[: max(count - 1, 0) if count > 2 else count]
        slots = torch.randperm(12, generator=generator)[: len(matched)]
        matches.append((slots, matched))
    ylabel = None
    if with_origins:
        ylabel = torch.zeros(batch_size, num_elements, len(LABEL_FEATURES))
        ylabel[..., LABEL_FEATURES.index("particle_number")] = ytarget[..., pn_index]
        ylabel[..., LABEL_FEATURES.index("origin")] = torch.randint(1, 4, (batch_size, num_elements), generator=generator).float()
    batch = SimpleNamespace(X=features * mask[..., None], mask=mask, ytarget=ytarget, ytarget_set=ytarget_set, target_mask=target_mask, ylabel=ylabel)
    generator = torch.Generator().manual_seed(seed + 1)
    grouping = (
        torch.nn.functional.normalize(torch.randn(batch_size, num_elements, 8, generator=generator), dim=-1),
        torch.nn.functional.normalize(torch.randn(batch_size, 12, 8, generator=generator), dim=-1),
        torch.randn(batch_size, num_elements, 1, generator=generator),
    )
    return grouping, batch, matches


LOSS_OPTIONS = [
    dict(),
    dict(chunk_size=3),
    dict(chunk_size=1024, activation_checkpointing=False),
    dict(detector_balanced=True),
    dict(tracker_particle_balanced=True),
    dict(tracker_particle_balanced=True, detector_balanced=True, chunk_size=5),
    dict(origins=[1, 2], excluded_as="ignore"),
    dict(origins=[1], excluded_as="background", detector_balanced=True),
    dict(background_weight=0.37),
]


@pytest.mark.parametrize("options", LOSS_OPTIONS)
@pytest.mark.parametrize("lengths,num_targets", [([23, 0, 5, 40], [6, 0, 2, 9]), ([64, 64, 17], [10, 1, 3]), ([4, 9], [0, 0])])
def test_hit_grouping_loss_matches_reference(options, lengths, num_targets):
    grouping, batch, matches = make_loss_batch(lengths, num_targets, seed=sum(lengths), with_origins="origins" in options)

    def evaluate(loss_fn):
        tensors = tuple(value.clone().requires_grad_() for value in grouping)
        loss = loss_fn(tensors, batch, matches, **options)
        # Reentrant checkpointing supports .backward() only.
        loss.backward()
        return loss.detach(), [value.grad for value in tensors]

    reference, actual = evaluate(legacy_hit_grouping_loss), evaluate(hit_grouping_loss)
    torch.testing.assert_close(actual[0], reference[0], **TIGHT)
    for expected, value in zip(reference[1], actual[1]):
        torch.testing.assert_close(value, expected, **TIGHT)


def legacy_decoder(decoder):
    decoder._input_conditioned_queries = types.MethodType(legacy_input_conditioned_queries, decoder)
    decoder._group_hits = types.MethodType(legacy_group_hits, decoder)
    return decoder


@pytest.mark.parametrize(
    "overrides", [dict(), dict(tracker_group_readout=True, tracker_momentum_readout=False), dict(proposal_mode="topk", num_slots=30)]
)
@pytest.mark.parametrize("lengths", LENGTHS)
def test_full_decoder_forward_backward_matches_reference(overrides, lengths):
    memory, mask, features = make_events(lengths, seed=19)
    new = make_decoder(seed=4, **overrides)
    old = legacy_decoder(make_decoder(seed=4, **overrides))

    def forward(decoder):
        return lambda m: decoder(m, mask, features)

    reference = run(forward(old), old, memory)
    actual = run(forward(new), new, memory)
    assert_equivalent(reference, actual, grad_tolerance=dict(rtol=1e-4, atol=1e-5))


def test_full_decoder_matches_reference_under_bfloat16_autocast():
    memory, mask, features = make_events([40, 0, 25, 33], seed=23)
    new = make_decoder(seed=5)
    old = legacy_decoder(make_decoder(seed=5))

    def forward(decoder):
        def call(m):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                return decoder(m, mask, features)

        return call

    reference = run(forward(old), old, memory)
    actual = run(forward(new), new, memory)
    for expected, value in zip(reference[0], actual[0]):
        torch.testing.assert_close(value, expected, rtol=2e-2, atol=2e-2)
    # BF16 weight gradients accumulate in a differently shaped matmul: allow
    # two BF16 ulps of each tensor's scale.
    for expected, value in zip(reference[1], actual[1]):
        assert (expected is None) == (value is None)
        if expected is not None:
            assert (value - expected).abs().max() <= 2**-7 * expected.abs().max().clamp_min(1e-6)
