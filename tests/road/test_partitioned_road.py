from unittest.mock import patch

import numpy as np

from highway_env.road.lane import StraightLane
from highway_env.road.partitioned_road import PartitionedRoadNetwork
from highway_env.road.road import RoadNetwork


def test_partitioned_road_network():
    nearby_lane = StraightLane([0, 0], [50, 0])
    distant_lane = StraightLane([0, 1_000], [50, 1_000])
    regular = RoadNetwork()
    partitioned = PartitionedRoadNetwork()
    for network in (regular, partitioned):
        network.add_lane("near-start", "near-end", nearby_lane)
        network.add_lane("far-start", "far-end", distant_lane)

    nearby_position = np.array([25, 1])
    expected = regular.get_closest_lane_index(nearby_position, heading=0)
    # Verify that the partition filters out distant lanes without using a clock.
    with patch.object(
        distant_lane, "distance_with_heading", wraps=distant_lane.distance_with_heading
    ) as distance:
        assert partitioned.get_closest_lane_index(nearby_position, heading=0) == expected
        distance.assert_not_called()

    # Empty partitions still use the regular search.
    unindexed_position = np.array([25, 750])
    assert partitioned.get_closest_lane_index(
        unindexed_position, heading=0
    ) == regular.get_closest_lane_index(unindexed_position, heading=0)
