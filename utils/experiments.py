import numpy as np

from .separation import GraDe, ImGraDe, calculate_sdr
from .signals import gma_sources, normalized_theta, source_moments


def compare_once(graph, removed):
    """Generate one mixture and return per-source SDR for GraDe and ImGraDe."""
    rng = np.random.default_rng()
    _, d, _ = graph.svd()
    sources = gma_sources(graph.adjacency, normalized_theta(d, 4))
    observations = rng.standard_normal((4, 4)) @ sources

    estimated_GraDe = GraDe(observations, graph)
    estimated_ImGraDe = ImGraDe(observations, graph, removed)

    SDR_GraDe = calculate_sdr(estimated_GraDe, sources)
    SDR_ImGraDe = calculate_sdr(estimated_ImGraDe, sources)
    return SDR_GraDe, SDR_ImGraDe


def moment_trials(adjacency, singular_values, repetitions):
    moments = np.zeros((4, 4, repetitions))
    ratios = np.zeros_like(moments)
    measure = np.zeros(repetitions)
    theta = normalized_theta(singular_values, 4, random_second=False)

    for repetition in range(repetitions):
        sources = gma_sources(adjacency, theta)
        moments[:, :, repetition], ratios[:, :, repetition], measure[repetition] = source_moments(
            sources, adjacency
        )

    return moments, ratios, measure
