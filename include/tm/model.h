// TrafficMinds - road network and vehicle data structures.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tmind {

// Directions on the grid. Edge slot id = junction * 4 + direction it leaves in.
enum Dir : int { N = 0, E = 1, S = 2, W = 3 };
inline int opposite(int d) { return (d + 2) & 3; }
// Signal group of a direction: 0 = north-south, 1 = east-west.
inline int dir_group(int d) { return d & 1; }

struct Network {
    int rows = 0, cols = 0;
    int L = 0;                         // cells per edge
    std::vector<uint8_t> edge_valid;   // per edge slot (border slots are invalid)

    int num_junctions() const { return rows * cols; }
    int num_edge_slots() const { return rows * cols * 4; }

    // Neighbouring junction of j in direction d, or -1 at the border.
    int neighbor(int j, int d) const {
        int r = j / cols, c = j % cols;
        switch (d) {
            case N: --r; break;
            case E: ++c; break;
            case S: ++r; break;
            default: --c; break;
        }
        if (r < 0 || r >= rows || c < 0 || c >= cols) return -1;
        return r * cols + c;
    }
    // Edge leaving j towards direction d (-1 if none).
    int out_edge(int j, int d) const { return edge_valid[j * 4 + d] ? j * 4 + d : -1; }
    // Edge arriving at j from its neighbour on side d (-1 if none).
    int in_edge(int j, int d) const {
        int nb = neighbor(j, d);
        return nb < 0 ? -1 : nb * 4 + opposite(d);
    }
    static int edge_from(int e) { return e >> 2; }
    static int edge_dir(int e) { return e & 3; }
    int edge_to(int e) const { return neighbor(e >> 2, e & 3); }
};

Network make_grid(int rows, int cols, int L);

enum VehState : uint8_t { PENDING = 0, ACTIVE = 1, DONE = 2 };

// Structure-of-arrays layout: fast on CPUs and coalesced on the GPU.
struct Vehicles {
    int n = 0;
    std::vector<int> edge, cell, speed, new_cell;
    std::vector<int> route_off, route_len, route_pos;
    std::vector<int> origin, depart, finish, wait;
    std::vector<uint8_t> state;
    std::vector<int> route_edges;      // all routes, flattened

    void resize(int count);
};

struct Trip {
    int depart;
    int origin;   // junction id
    int dest;     // junction id
};

} // namespace tmind
