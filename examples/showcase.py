"""FlexData Showcase — multi-asset data exploration.

Demonstrates:
  1. fd.get() for equities, futures, crypto (static instruments)
  2. fd.universe() for dynamic universe construction & composition analysis

Run modes:
  Interactive (IPython/Jupyter):  IS_INTERACTIVE=True (default), renders rich
      markdown, inline charts, display() for DataFrames.
  Script (terminal):  auto-detected when no IPython kernel found; uses print()
      and plt.show() with blocking.

Usage:
  # Interactive — run in IPython / VS Code interactive / Jupyter
  %run showcase.py

  # Script — run from terminal
  python showcase.py
"""
import warnings
import photondata as fd
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

# ── Mode detection ──────────────────────────────────────────────────
IS_INTERACTIVE = True
try:
    get_ipython()  # type: ignore[name-defined]
except NameError:
    IS_INTERACTIVE = False

if not IS_INTERACTIVE:
    warnings.filterwarnings("ignore", ".*FigureCanvas.*non-interactive.*")

# ── Dark theme ──────────────────────────────────────────────────────
plt.style.use("dark_background")
plt.rcParams.update({
    "figure.facecolor": "#1e1e1e",
    "axes.facecolor": "#2a2a2a",
    "axes.edgecolor": "#555555",
    "axes.labelcolor": "#cccccc",
    "text.color": "#dddddd",
    "xtick.color": "#aaaaaa",
    "ytick.color": "#aaaaaa",
    "grid.color": "#3a3a3a",
    "grid.alpha": 0.6,
    "axes.grid": True,
    "grid.linestyle": "--",
    "figure.figsize": (14, 7),
    "font.size": 11,
    "axes.titlesize": 13,
    "legend.facecolor": "#2a2a2a",
    "legend.edgecolor": "#555555",
})
COLORS = ["#4fc3f7", "#81c784", "#ffb74d", "#e57373", "#ba68c8",
          "#4dd0e1", "#aed581", "#ff8a65", "#f06292", "#9575cd"]

START = "2006-01-01"

# ── Display helpers ─────────────────────────────────────────────────

def md(text: str):
    """Render markdown (rich in IPython, plain in terminal)."""
    if IS_INTERACTIVE:
        from IPython.display import display, Markdown
        display(Markdown(text))
    else:
        print(text)

def show(df: pd.DataFrame, title: str | None = None, n: int = 5):
    """Show head + tail of a DataFrame."""
    if title:
        md(f"**{title}**")
    if IS_INTERACTIVE:
        from IPython.display import display
        md("*Head:*")
        display(df.head(n))
        md("*Tail:*")
        display(df.tail(n))
    else:
        print("Head:")
        print(df.head(n).to_string())
        print("\nTail:")
        print(df.tail(n).to_string())
        print()

def show_series(s: pd.Series, title: str | None = None):
    """Show a full Series (e.g. symbol counts)."""
    if title:
        md(f"**{title}**")
    if IS_INTERACTIVE:
        from IPython.display import display
        display(s.to_frame())
    else:
        print(s.to_string())
        print()

def finalize_plot():
    """Display current figure and free memory."""
    plt.tight_layout()
    if IS_INTERACTIVE:
        plt.show()
    else:
        plt.show(block=False)
        plt.pause(0.3)
    plt.close("all")

# ── Analysis helpers ────────────────────────────────────────────────

def plot_closes_subplots(df_stacked: pd.DataFrame, syms: list[str],
                         suptitle: str, logy: bool = True):
    """Plot close prices from stacked (time,symbol)-indexed DataFrame."""
    closes = df_stacked["close"].unstack()
    fig, axes = plt.subplots(len(syms), 1, figsize=(14, 3 * len(syms)), sharex=True)
    if len(syms) == 1:
        axes = [axes]
    for i, (ax, sym) in enumerate(zip(axes, syms)):
        s = closes[sym].dropna() if sym in closes.columns else pd.Series(dtype=float)
        if s.empty:
            ax.set_title(f"{sym} — no data")
            continue
        s.plot(ax=ax, logy=logy, color=COLORS[i % len(COLORS)], linewidth=1.0)
        ax.set_title(f"{sym}  ({s.index.min().date()} → {s.index.max().date()}, {len(s)} bars)")
        ax.set_ylabel("Close" + (" (log)" if logy else ""))
        ax.set_xlabel("")
    fig.suptitle(suptitle, fontsize=14, y=1.01, color="#eeeeee")
    finalize_plot()


def universe_analysis(univ: pd.DataFrame, label: str, top_freq: int = 100,
                      heatmap_n: int = 20):
    """Analyze a universe DataFrame: member count, top symbols, composition."""
    idx = univ.reset_index()
    n_total = idx["symbol"].nunique()
    top_freq = min(top_freq, n_total)
    heatmap_n = min(heatmap_n, n_total)

    # Show head/tail
    show(univ, f"{label} universe — stacked OHLCV ({n_total} unique symbols)")

    # Top symbols by frequency of appearance
    sym_counts = idx.groupby("symbol").size().sort_values(ascending=False)
    sym_counts.name = "days_in_universe"
    show_series(sym_counts.head(top_freq),
                f"Top {top_freq} symbols by days in universe")

    # Member count per day
    members_per_day = idx.groupby("time")["symbol"].nunique()

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # Panel 1: universe size over time
    members_per_day.plot(ax=axes[0], color=COLORS[0], linewidth=0.8)
    axes[0].set_title(f"{label} — Universe Size Over Time")
    axes[0].set_ylabel("Number of symbols")
    axes[0].axhline(members_per_day.median(), color=COLORS[2], ls="--", lw=0.8,
                    label=f"median={members_per_day.median():.0f}")
    axes[0].legend()

    # Panel 2: top-N membership heatmap (weekly resolution)
    top_syms = sym_counts.head(heatmap_n).index.tolist()
    membership = idx.pivot_table(index="time", columns="symbol",
                                 values="close", aggfunc="count")
    membership = membership.reindex(columns=top_syms).fillna(0).clip(upper=1)
    weekly = membership.resample("W").mean()
    im = axes[1].pcolormesh(weekly.index, range(len(top_syms)),
                            weekly.T.values, cmap="inferno", shading="auto")
    axes[1].set_yticks(range(len(top_syms)))
    axes[1].set_yticklabels(top_syms, fontsize=8)
    axes[1].set_title(f"{label} — Top {heatmap_n} Symbols Presence (weekly avg)")
    cb = plt.colorbar(im, ax=axes[1], label="Presence fraction")
    cb.ax.yaxis.set_tick_params(color="#aaaaaa")
    plt.setp(cb.ax.yaxis.get_ticklabels(), color="#aaaaaa")

    finalize_plot()
    return sym_counts


# ═════════════════════════════════════════════════════════════════════
# MAIN SECTIONS
# ═════════════════════════════════════════════════════════════════════

def section_static_equities():
    md("## 1a. Equities — QQQ, AAPL, META")
    md(f"Daily adjusted OHLCV from Polygon, {START} → present.")
    syms = ["QQQ", "AAPL", "META"]
    df = fd.get(syms, start=START)
    show(df, "Equities daily (stacked)")
    plot_closes_subplots(df, syms, "Equities — Adjusted Close (log scale)")
    return df


def section_static_futures():
    md("## 1b. Futures — NQ, ES, GC")
    md(f"Continuous back-adjusted daily bars from Databento, {START} → present.  \n"
       "*Bond futures (ZN/ZB) not available locally; using ES (S&P 500) instead.*")
    syms = ["NQ", "ES", "GC"]
    df = fd.get(syms, market="futures", start=START)
    show(df, "Futures daily (stacked)")
    plot_closes_subplots(df, syms, "Futures — Continuous Adjusted Close (log scale)")
    return df


def section_static_crypto():
    md("## 1c. Crypto — BTCUSDT, ETHUSDT, SOLUSDT")
    md("USDT-margined perpetual futures from Binance (daily klines).  \n"
       f"Requested from {START}, actual data starts ~2019–2020.")
    syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    df = fd.get(syms, market="crypto", start=START)
    show(df, "Crypto daily (stacked)")
    plot_closes_subplots(df, syms, "Crypto Perpetuals — Close (log scale)")
    return df


def section_universe_equities():
    md("## 2a. Equities Universe — Top 10 by Rolling Nominal")
    md("Dynamic universe: top 10 stocks/ETFs by 63-day median of "
       "`close × volume`, daily rebalancing.  \n"
       f"Period: {START} → present.  Source: Polygon adjusted.")
    univ = fd.universe(top=10, start=START)
    universe_analysis(univ, "Equities", top_freq=100, heatmap_n=20)
    return univ


def section_universe_futures():
    md("## 2b. Futures Universe — Top 10 by Rolling Nominal")
    md("Dynamic universe: top 10 futures products by 63-day median of "
       "`close × volume`.  \n"
       "Only ~28 products available, so top 10 is a meaningful slice.")
    univ = fd.universe(top=10, source="databento/futures", start=START,
                       min_price=0.0)
    universe_analysis(univ, "Futures", top_freq=28, heatmap_n=20)
    return univ


def section_universe_crypto():
    md("## 2c. Crypto Universe — Top 10 by Rolling Nominal")
    md("Dynamic universe: top 10 USDT-M perpetuals by 63-day median of "
       "`close × volume`.  \n"
       "~666 symbols available. `adjusted=False`, `min_price=0`.")
    univ = fd.universe(top=10, source="binance/crypto", adjusted=False,
                       min_price=0.0, start=START)
    universe_analysis(univ, "Crypto", top_freq=100, heatmap_n=20)
    return univ


# ═════════════════════════════════════════════════════════════════════

def main():
    md("# FlexData Showcase")
    md("Multi-asset data exploration: equities, futures, crypto.  \n"
       f"Period: last ~20 years ({START} → present).")

    md("---")
    md("# 1. Static Instruments")
    md("Fetch daily data for a fixed set of representative tickers per asset class.")
    section_static_equities()
    section_static_futures()
    section_static_crypto()

    md("---")
    md("# 2. Dynamic Universes")
    md("Construct rolling top-10 universes ranked by traded nominal "
       "(`close × volume`), then analyze composition stability.")
    section_universe_equities()
    section_universe_futures()
    section_universe_crypto()

    md("---")
    md("*Showcase complete.*")


if __name__ == "__main__":
    main()
