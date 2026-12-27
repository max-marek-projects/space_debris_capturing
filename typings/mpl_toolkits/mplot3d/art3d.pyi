from matplotlib.lines import Line2D
from numpy.typing import ArrayLike

class Line3D(Line2D):
    def set_3d_properties(self, zs: ArrayLike) -> None: ...
