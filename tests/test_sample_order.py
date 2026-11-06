import numpy as np
import pytest
import torch

from amplify_ally.dataset.dataloader import compute_sample_order, get_rank_values


def test__get_rank_values__lambda_returns_raw_lambdas():
    lambdas = torch.tensor([0.5, 2.0, 0.0, 1.0])
    flag = np.array([1, 8, 0, 2])

    np.testing.assert_allclose(get_rank_values(lambdas, flag, "lambda"), lambdas.numpy())


def test__get_rank_values__lambda_per_visit_divides_seen_by_visits():
    lambdas = torch.tensor([0.4, 2.0, 0.9])
    flag = np.array([1, 10, 3])

    np.testing.assert_allclose(get_rank_values(lambdas, flag, "lambda_per_visit"), [0.4, 0.2, 0.3], rtol=1e-6)


def test__get_rank_values__lambda_per_visit_rescales_unseen_to_seen_scale():
    # seen: lambda 2.0 / 4 visits -> per-visit mean 0.5, raw mean 2.0 -> unseen scaled by 0.25
    lambdas = torch.tensor([2.0, 1.2])
    flag = np.array([4, 0])

    np.testing.assert_allclose(get_rank_values(lambdas, flag, "lambda_per_visit"), [0.5, 0.3], rtol=1e-6)


def test__get_rank_values__lambda_per_visit_with_nothing_seen_returns_raw_lambdas():
    lambdas = torch.tensor([0.3, 0.7])
    flag = np.zeros(2)

    np.testing.assert_allclose(get_rank_values(lambdas, flag, "lambda_per_visit"), lambdas.numpy())


def test__get_rank_values__unknown_rank_key_raises():
    with pytest.raises(ValueError):
        get_rank_values(torch.zeros(2), np.zeros(2), "lambda_per_step")


def test__compute_sample_order__lambda_per_visit_ranks_hard_per_visit_sample_first():
    # Sample 0 has the larger raw lambda only because it was seen 10 times;
    # sample 1 violates more per visit and should come first.
    embeddings = torch.zeros(3, 4)
    lambdas = torch.tensor([2.0, 0.5, 0.1])
    flag = np.array([10, 1, 1])

    by_lambda = compute_sample_order(embeddings, lambdas, flag, n_clusters=1, rank_key="lambda")
    by_per_visit = compute_sample_order(embeddings, lambdas, flag, n_clusters=1, rank_key="lambda_per_visit")

    assert by_lambda.tolist() == [0, 1, 2]
    assert by_per_visit.tolist() == [1, 0, 2]


def test__compute_sample_order__default_rank_key_matches_explicit_lambda():
    rng = np.random.default_rng(0)
    embeddings = torch.from_numpy(rng.normal(size=(200, 8)).astype(np.float32))
    lambdas = torch.from_numpy(rng.random(200).astype(np.float32))
    flag = rng.integers(0, 5, size=200)

    default = compute_sample_order(embeddings.clone(), lambdas, n_clusters=4)
    explicit = compute_sample_order(embeddings.clone(), lambdas, flag, n_clusters=4, rank_key="lambda")

    np.testing.assert_array_equal(default, explicit)
    assert sorted(default.tolist()) == list(range(200))


def test__get_rank_values__random_ignores_lambdas():
    flag = np.array([1, 5, 0, 2])

    low = get_rank_values(torch.zeros(4), flag, "random", seed=100, rd=3)
    high = get_rank_values(torch.full((4,), 9.0), flag, "random", seed=100, rd=3)

    np.testing.assert_array_equal(low, high)


def test__get_rank_values__random_is_reproducible_and_changes_each_round():
    lambdas = torch.zeros(1000)

    rd3 = get_rank_values(lambdas, None, "random", seed=100, rd=3)
    rd3_again = get_rank_values(lambdas, None, "random", seed=100, rd=3)
    rd4 = get_rank_values(lambdas, None, "random", seed=100, rd=4)

    np.testing.assert_array_equal(rd3, rd3_again)
    assert not np.array_equal(rd3, rd4)


def test__compute_sample_order__random_keeps_cluster_round_robin():
    # Two well-separated clusters of 3: random order within each, but the
    # round-robin must still alternate clusters.
    embeddings = torch.cat([torch.zeros(3, 2), torch.full((3, 2), 100.0)])
    lambdas = torch.tensor([9.0, 8.0, 7.0, 0.3, 0.2, 0.1])

    order = compute_sample_order(embeddings, lambdas, n_clusters=2, rank_key="random", seed=100, rd=3)

    in_first = [i < 3 for i in order.tolist()]
    assert in_first[0::2] == [in_first[0]] * 3
    assert in_first[1::2] == [not in_first[0]] * 3


def test__compute_sample_order__random_is_a_permutation():
    rng = np.random.default_rng(0)
    embeddings = torch.from_numpy(rng.normal(size=(200, 8)).astype(np.float32))

    order = compute_sample_order(embeddings, torch.zeros(200), n_clusters=4, rank_key="random", rd=5)

    assert sorted(order.tolist()) == list(range(200))
