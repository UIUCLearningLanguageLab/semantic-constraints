"""Count the structural types of equal divisions for 1 to 6 binary features."""

import _setup  # noqa: F401
from structural_types.types import count_types

print("features  equal divisions        types of equal divisions  types of any size")
for n in range(1, 7):
    print("{:8}  {:<21}  {:<24}  {}".format(n, *count_types(n)))
