#include "tm/model.h"

namespace tmind {

Network make_grid(int rows, int cols, int L) {
    Network net;
    net.rows = rows;
    net.cols = cols;
    net.L = L;
    net.edge_valid.assign(static_cast<size_t>(rows) * cols * 4, 0);
    for (int j = 0; j < rows * cols; ++j)
        for (int d = 0; d < 4; ++d)
            net.edge_valid[j * 4 + d] = net.neighbor(j, d) >= 0 ? 1 : 0;
    return net;
}

void Vehicles::resize(int count) {
    n = count;
    edge.assign(count, -1);
    cell.assign(count, 0);
    speed.assign(count, 0);
    new_cell.assign(count, 0);
    route_off.assign(count, 0);
    route_len.assign(count, 0);
    route_pos.assign(count, 0);
    origin.assign(count, 0);
    depart.assign(count, 0);
    finish.assign(count, -1);
    wait.assign(count, 0);
    state.assign(count, PENDING);
    route_edges.clear();
}

} // namespace tmind
