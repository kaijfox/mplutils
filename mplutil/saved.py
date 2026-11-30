"""Saving, loading, and recombining pickled figures.

Exploratory figures saved with `save_fig` (or the `fig` format of
`mplutil.nb.plot_finalizer`) can be reloaded with `load_fig` and their axes
recombined into explanatory figures with `combine_axes`.
"""

import pickle
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import _pylab_helpers
from matplotlib.axes import Axes
from matplotlib.figure import Figure

# File extension used by `plot_finalizer` for the `fig` format.
FIG_EXT = "p"


def save_fig(fig, path, compress=3):
    """Pickle a figure with joblib, recording the matplotlib version it was saved with.

    The figure is stored as pickled bytes alongside the version, so `load_fig` can
    warn about a version mismatch before attempting to unpickle.
    """
    import joblib

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"mpl_version": matplotlib.__version__, "fig": pickle.dumps(fig)}
    joblib.dump(payload, path, compress=compress)
    return path


def load_fig(path, show=False):
    """Load a figure saved with `save_fig`.

    Warns if the saved matplotlib version differs from the current one. Unpickled
    figures are not registered with pyplot; pass show=True to register them so
    that plt.show / inline display work. Figures only used as a source for
    `combine_axes` don't need this.
    """
    import joblib

    payload = joblib.load(path)
    saved, current = payload["mpl_version"], matplotlib.__version__
    if saved != current:
        warnings.warn(
            f"{path} was saved with matplotlib {saved}, but {current} is installed; "
            "the figure may not load or render correctly.",
            stacklevel=2,
        )
    try:
        fig = pickle.loads(payload["fig"])
    except Exception as e:
        raise RuntimeError(
            f"Failed to unpickle {path} (saved with matplotlib {saved}, "
            f"current {current})"
        ) from e

    if show:
        _register_with_pyplot(fig)
    return fig


def _register_with_pyplot(fig):
    """Give a figure created outside pyplot a manager, making it the current figure."""
    num = max(plt.get_fignums(), default=0) + 1
    manager = plt._get_backend_mod().new_figure_manager_given_figure(num, fig)
    _pylab_helpers.Gcf._set_new_active_manager(manager)


def _as_axes(item):
    """Resolve a `combine_axes` cell (Axes, Figure, path, or None) to Axes or None."""
    if item is None or isinstance(item, Axes):
        return item
    if isinstance(item, (str, Path)):
        item = load_fig(item)
    if isinstance(item, Figure):
        axes = item.get_axes()
        if len(axes) != 1:
            raise ValueError(
                f"A figure passed to combine_axes must have exactly one axes, "
                f"got {len(axes)}; pass its axes individually instead."
            )
        return axes[0]
    raise TypeError(f"Cannot use {type(item).__name__} as a combine_axes cell")


def _move_axes(ax, fig):
    """Detach `ax` from its figure and re-point its transforms at `fig`."""
    ax.remove()
    for a in ax.findobj():
        if hasattr(a, "_parent_figure"):
            a._parent_figure = fig
    ax.bbox._transform = fig.transSubfigure
    ax.bbox.set_children(ax._position, fig.transSubfigure)
    ax.bbox.invalidate()
    fig.add_axes(ax)


def reset_ticks(axes):
    """Re-apply the rcParams tick style to moved axes.

    Axes moved by `combine_axes` keep tick marks and label offsets bound to
    their source figure (x marks vanish, y labels touch their marks); setting
    the tick parameters again rebuilds them. Tick labels are left as they are.

    Parameters
    ----------
    axes : np.ndarray or matplotlib.axes.Axes
        Axes (any shape); None entries are skipped.
    """
    for a in np.ravel(axes):
        if a is None:
            continue
        for axis in "xy":
            a.tick_params(
                axis=axis,
                which="major",
                length=plt.rcParams[f"{axis}tick.major.size"],
                width=plt.rcParams[f"{axis}tick.major.width"],
                pad=plt.rcParams[f"{axis}tick.major.pad"],
                direction="out",
            )


def combine_axes(
    axs, width=6.5, height=None, height_ratios=None, width_ratios=None, src_rows=1
):
    """Move axes of separate (e.g. loaded) figures into one new figure.

    Unpickled axes keep transforms bound to their source figure, so they are
    re-pointed at the new one and their ticks rebuilt (`reset_ticks`). The new
    figure is a `rows x columns` grid of equal cells.

    Parameters
    ----------
    axs : list or np.ndarray
        1D is one row, 2D is rows x columns. Each cell is an Axes, a
        single-axes Figure, a path to a figure saved with `save_fig`, or None
        to leave the cell empty.
    width : float, default 6.5
        Figure width (in); 6.5 fits a page with 1-inch margins.
    height : float, optional
        Figure height (in); default rows x tallest source figure / `src_rows`.
    height_ratios, width_ratios : list of float, optional
        Relative row heights and column widths; default equal cells.
    src_rows : int, default 1
        Rows of axes in a source figure, for the default `height`.

    Returns
    -------
    fig, axes : matplotlib.figure.Figure, np.ndarray
        The new figure and the moved axes in the shape of `axs`.
    """
    cells = np.empty(np.shape(np.asarray(axs, dtype=object)), dtype=object)
    for idx, item in np.ndenumerate(np.asarray(axs, dtype=object)):
        cells[idx] = _as_axes(item)
    grid = np.atleast_2d(cells)
    nrows, ncols = grid.shape
    sources = [a.figure for a in grid.flat if a is not None]
    if not sources:
        raise ValueError("combine_axes needs at least one non-empty cell")

    H = height or nrows * max(f.get_figheight() for f in sources) / src_rows
    new = plt.figure(figsize=(width, H), dpi=sources[0].dpi)
    # plot_finalizer runs tight_layout, which needs a subplotspec per axes
    gs = new.add_gridspec(
        nrows, ncols, height_ratios=height_ratios, width_ratios=width_ratios
    )
    for (r, c), ax in np.ndenumerate(grid):
        if ax is None:
            continue
        _move_axes(ax, new)
        ax.set_subplotspec(gs[r, c])
    reset_ticks(cells)
    return new, cells
