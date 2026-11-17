import re
import sys
from pathlib import Path

if len(sys.argv) < 2:
    print("Error: Please provide a file path as an argument.")
    sys.exit(1)

input_path = Path(sys.argv[1])

with open(input_path, "r") as f:
    raw = f.read()

# Split into tokens (handles spaces, tabs, and newlines)
tokens = raw.split()

# Parse: each time we see "circleN", start a new circle
circles = {}
current_circle = None
for token in tokens:
    if token.startswith("circle"):
        current_circle = token
        circles[current_circle] = []
    else:
        if current_circle is not None:
            circles[current_circle].append(token)

new_filename = f"{input_path.stem}_circles_table.txt"
output_path = input_path.with_name(new_filename)


# Write out one row per (node, circle) pair
with open(output_path, "w") as out:
    out.write("NodeID\tCircle\n")
    for circle_name, nodes in circles.items():
        for node in nodes:
            out.write(f"{node}\t{circle_name}\n")

print(f"Done. {len(circles)} circles, {sum(len(v) for v in circles.values())} total memberships.")
