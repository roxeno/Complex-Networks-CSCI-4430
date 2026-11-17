import sys
from pathlib import Path

if len(sys.argv) < 2:
    print("Error: Please provide a file path as an argument.")
    sys.exit(1)

input_path = Path(sys.argv[1])

with open(input_path, "r") as f:
    lines = f.readlines()

# Parse: each line is one circle. First token = circle name, rest = node IDs.
circles = {}
for line in lines:
    tokens = line.split()
    if len(tokens) < 2:
        continue  # skip empty or malformed lines
    circle_name = tokens[0]
    node_ids = tokens[1:]
    circles[circle_name] = node_ids

new_filename = f"{input_path.stem}_circles_table.txt"
output_path = input_path.with_name(new_filename)

# Write out one row per (node, circle) pair
with open(output_path, "w") as out:
    out.write("NodeID\tCircle\n")
    for circle_name, nodes in circles.items():
        for node in nodes:
            out.write(f"{node}\t{circle_name}\n")

print(f"Done. {len(circles)} circles, {sum(len(v) for v in circles.values())} total memberships.")
print(f"Wrote: {output_path}")