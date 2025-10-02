import numpy as np
import heapq
import argparse

# make node class
class Node:
    def __init__(self, i, j, g_n, f_n, angle, parent=None):
        self.i = i
        self.j = j
        self.g_n = g_n
        self.f_n = f_n
        self.angle = angle # angle / action of the robot for this state 
        self.parent = parent

    def __lt__(self, other):
        return self.f_n < other.f_n
        # use this to make the heapq


# read in input file and put workspace into numpy array 
def read_input(file_path):
    with open(file_path, 'r') as file:
        lines = file.readlines()
    print("Input file has been read")
    # parse start and goal positions from line 1 - inverting so we can use as indices
    start_goal = lines[0].strip().split()
    start_pos = (int(start_goal[1]), int(start_goal[0]))
    print("start postion: " + str(start_pos))
    goal_pos = (int(start_goal[3]), int(start_goal[2]))
    print("goal position: " + str(goal_pos))
    
    # parse the workspace grid from the rest of the lines 
    workspace = []
    for line in lines[1:]:
        row = list(map(int, line.strip().split()))
        workspace.append(row)
    
    # convert to numpy array
    workspace = np.array(workspace)

    # flip numpy array so that (0,0) of numpy array corresponds 
    # to bottom left of input file array
    workspace = np.flipud(workspace)
    return start_pos, goal_pos, workspace

def get_angle(angle):
    return angle * 45

def calculate_angle_cost(curr_angle, next_angle, k):
        
    # calculate the angle cost
    theta_curr = get_angle(curr_angle)
    theta_next = get_angle(next_angle)
    delta_theta = abs(theta_next - theta_curr)

    # normalize the angle
    if delta_theta > 180:
        delta_theta = 360 - delta_theta
    angle_cost = k * (delta_theta / 180)
    return angle_cost

def calculate_distance_cost(curr_i, curr_j, next_i, next_j):
    # calculate the distance cost
    if (curr_i == next_i) or (curr_j == next_j):
        # vertical or horizontal move
        return 1
    else:
        # diagonal move
        return np.sqrt(2)

def step_cost(curr_i, curr_j, next_i, next_j, curr_angle, next_angle, k):

    distance_cost = calculate_distance_cost(curr_i, curr_j, next_i, next_j)
    angle_cost = calculate_angle_cost(curr_angle, next_angle, k)
    
    return distance_cost + angle_cost

# heuristic function to calculate the Euclidean distance
def heuristic(pos1, pos2):
    return np.sqrt((pos1[0] - pos2[0]) ** 2 + (pos1[1] - pos2[1]) ** 2)

def get_neighbors(i, j):
    neighbors = []
    neighbors.append((i, j + 1))  # east
    neighbors.append((i + 1, j + 1))  # northeast
    neighbors.append((i + 1, j))  # north
    neighbors.append((i + 1, j - 1))  # northwest
    neighbors.append((i, j - 1))  # west
    neighbors.append((i - 1, j - 1))  # southwest
    neighbors.append((i - 1, j))  # south
    neighbors.append((i - 1, j + 1))  # southeast
    return neighbors


# A* search algorithm
def a_star(start_pos, goal_pos, workspace, k):
    # initialize the frontier list and reached table
    frontier = []
    reached = {}

    # initialize the start node and push it onto the frontier and into reached
    init_f_n = round(heuristic(start_pos, goal_pos), 2)
    start_node = Node(start_pos[0], start_pos[1], 0, init_f_n, 0)  # (i, j, g(n), f(n), angle, parent=None)
    heapq.heappush(frontier, start_node)
    reached[(start_node.i, start_node.j)] = start_node

    # use this to keep track of whether we are at the initial state
    # so we can deal with the cost at the initial state
    initial_state = True
    
    while frontier:
        # pop the node with the lowest f(n)
        current_node = heapq.heappop(frontier)
        # check if we have reached the goal
        if (current_node.i, current_node.j) == goal_pos:
            # construct solution of actions by reconstructing the path
            print("goal reached")
            solution = []
            f_values = []
            while current_node:
                print("At node (" + str(current_node.i) + ", " + str(current_node.j) + "), angle = " + str(current_node.angle) + " and f(n) = " + str(current_node.f_n))
                if (current_node.i, current_node.j) != start_pos:
                    solution.append(current_node.angle)
                    # don't add the action for the start position
                f_values.append(current_node.f_n) # all f(n) values along the path
                if (current_node.i, current_node.j) != start_pos and (current_node.i, current_node.j) != goal_pos:
                    workspace[current_node.i, current_node.j] = 4
                    # only changing the workspace for the nodes along the path, not root or goal
                current_node = current_node.parent
            print("solution found")
            solution.reverse()
            f_values.reverse()
            depth = len(solution)
            nodes_generated = len(reached)
            return depth, nodes_generated, solution, f_values, workspace
        
        # generate neighbors
        neighbors = get_neighbors(current_node.i, current_node.j)

        for next_angle, (next_i, next_j) in enumerate(neighbors):
            # check if neighbor is within bounds and not an obstacle
            if (0 <= next_i < workspace.shape[0] and
                0 <= next_j < workspace.shape[1] and
                workspace[next_i, next_j] != 1):
                
                # calculate step cost
                if initial_state:
                    # special case for initial state
                    cost = calculate_distance_cost(current_node.i, current_node.j, next_i, next_j)
                else:
                    cost = step_cost(current_node.i, current_node.j, next_i, next_j, current_node.angle, next_angle, k)
                
                path_cost = current_node.g_n + cost
                f_n = round(path_cost + heuristic((next_i, next_j), goal_pos), 2)
                if ((next_i, next_j) not in reached) or (path_cost < reached[(next_i, next_j)].g_n):
                    # add neighbor (child) to frontier and reached if it's not already in reached or has a lower path cost
                    child_node = Node(next_i, next_j, path_cost, f_n, next_angle, current_node)
                    reached[(next_i, next_j)] = child_node
                    heapq.heappush(frontier, child_node)
                    # nodes_generated += 1
        initial_state = False  # after the first iteration, it's no longer the initial state
        
    # no path found 
    print("No path found")
    return None, None, None, 0, len(reached)


def write_output(file_path, depth, nodes_generated, solution, f_values, workspace):
    # function to produce output file 
    with open(file_path, 'w') as file:
        file.write(str(depth) + '\n')
        file.write(str(nodes_generated) + '\n')
        file.write(' '.join(map(str, solution)) + '\n')
        file.write(' '.join(map(str, f_values)) + '\n')
        for row in workspace:
            file.write(' '.join(map(str, row)) + '\n')
    print("Output file has been written")


def main():
    # parse input using argparse for easy implementation
    parser = argparse.ArgumentParser(description='Run A* path planning algorithm.')
    parser.add_argument('input_file', type=str, help='Input file name')
    parser.add_argument('k', type=float, help='Angle cost multiplier')
    parser.add_argument('output_file', type=str, help='Output file name')
    args = parser.parse_args()

    # read in input file and map workspace to numpy array
    start_pos, goal_pos, workspace = read_input(args.input_file)

    # run A* search algorithm
    depth, nodes_generated, solution, f_values, workspace = a_star(start_pos, goal_pos, workspace, args.k)
    print("A* search complete")

    # flip workspace back to original orientation
    workspace = np.flipud(workspace)

    # write output file
    write_output(args.output_file, depth, nodes_generated, solution, f_values, workspace)

if __name__ == "__main__":
    main()
