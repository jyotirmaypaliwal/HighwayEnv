import time

import numpy as np
import pytest

from highway_env.road.generation.generator import default_params, generate_random_lanes
from highway_env.road.lane import PolyLane
from highway_env.road.partitioned_road import PartitionedRoadNetwork
from highway_env.road.road import LineType, RoadNetwork


TIME_TRIALS = 100


def test_partitioned_road_network(monkeypatch):
    pytest.importorskip("noise")
    generation_params = default_params()
    generation_params["disable_prints"] = True

    rng = np.random.default_rng(42)
    distance_with_heading = PolyLane.distance_with_heading
    distance_checks = 0

    def count_distance_checks(lane, position, heading=None):
        nonlocal distance_checks
        distance_checks += 1
        return distance_with_heading(lane, position, heading)

    monkeypatch.setattr(PolyLane, "distance_with_heading", count_distance_checks)

    def get_distance_checks():
        return distance_checks

    target_num_endpoints = 2
    while target_num_endpoints <= 256:
        generation_params["target_num_endpoints"] = target_num_endpoints
        print(f"\ntarget_num_endpoints = {target_num_endpoints}")
        lanes = generate_random_lanes(rng, generation_params)

        (
            avg_elapsed_regular,
            avg_elapsed_partitioned,
            regular_checks,
            partitioned_checks,
        ) = assess_get_closest_index(lanes, rng, get_distance_checks)
        print("RoadNetwork v. PartitionedRoadNetwork: get_closest_lane_index")
        print(
            f"RoadNetwork avg elapsed time:\t{round(1000 * avg_elapsed_regular, 2)} ms"
        )
        print(
            f"PartitionedRoadNetwork avg elapsed time:\t{round(1000 * avg_elapsed_partitioned, 2)} ms"
        )
        assert partitioned_checks < regular_checks, (
            f"PartitionedRoadNetwork checked {partitioned_checks} lanes, "
            f"while RoadNetwork checked {regular_checks}"
        )

        target_num_endpoints *= 2


def assess_get_closest_index(lanes, rng, get_distance_checks):
    partitioned_net = create_partitioned_network(lanes)
    regular_net = create_regular_network(lanes)

    regular_checks = 0
    partitioned_checks = 0
    avg_elapsed_regular = 0
    avg_elapsed_partitioned = 0
    for _ in range(TIME_TRIALS):
        # Choosing a random centerpoint of a random lane
        position = rng.choice(rng.choice(lanes).points)
        heading = 0

        checks_before = get_distance_checks()
        start_time = time.perf_counter()
        regular_net.get_closest_lane_index(position, heading)
        elapsed = time.perf_counter() - start_time
        avg_elapsed_regular += elapsed / TIME_TRIALS
        regular_checks += get_distance_checks() - checks_before

        checks_before = get_distance_checks()
        start_time = time.perf_counter()
        partitioned_net.get_closest_lane_index(position, heading)
        elapsed = time.perf_counter() - start_time
        avg_elapsed_partitioned += elapsed / TIME_TRIALS
        partitioned_checks += get_distance_checks() - checks_before

    return (
        avg_elapsed_regular,
        avg_elapsed_partitioned,
        regular_checks,
        partitioned_checks,
    )


def create_partitioned_network(lanes) -> PartitionedRoadNetwork:
    net = PartitionedRoadNetwork(partition_gridsize=100)

    for lane in lanes:
        real_lane = PolyLane(
            lane_points=lane.points,
            left_boundary_points=lane.left_points,
            right_boundary_points=lane.right_points,
            line_types=(LineType.CONTINUOUS, LineType.CONTINUOUS),
        )
        net.add_lane_bidirectional(lane.start, lane.end, real_lane)

    return net


def create_regular_network(lanes) -> RoadNetwork:
    net = RoadNetwork()

    for lane in lanes:
        real_lane = PolyLane(
            lane_points=lane.points,
            left_boundary_points=lane.left_points,
            right_boundary_points=lane.right_points,
            line_types=(LineType.CONTINUOUS, LineType.CONTINUOUS),
        )
        net.add_lane_bidirectional(lane.start, lane.end, real_lane)

    return net
