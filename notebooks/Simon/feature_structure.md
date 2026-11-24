# Feature structure

How the analysis features of the Policy Pulse web app are built. Short version: every feature
follows the same hand-rolled pattern (a `layout` plus a `register_callbacks()`), is embedded in a
page, and reacts to one shared filter store. There is no base class; it's a convention.

## Overview

```
app/__main__.py              creates the Dash app, global layout (navbar, page_container, footer)
  └─ app/pages/*.py          one file per URL (index_page, trends_page, profile_page)
       └─ app/features/*.py  reusable building blocks, one module per chart/panel
            └─ app/data.py   process-wide data singletons (DataRepository + query_engine)
```

## 1. Pages compose features

`register_page(...)` in a page file defines a route. Pages are discovered because the app is
created with `use_pages=True`.

- `trends_page.py` is the main analysis page. `layout()` puts `filters.layout` on top, followed by
  a `dcc.Tabs` (`id="country-view-tabs"`) with six tabs:
  Resolutions, Agreement Map, Agreement Timeline, Agreement by Subject, Multilateral Overview,
  Word Cloud. Each tab embeds a feature's `layout`.
- `index_page.py` (landing page) reuses some of the same features (wordcloud, stats panel,
  recent resolutions).
- `profile_page.py` is the odd one out: a static, printable render driven by URL parameters. It
  does not use the filter store or feature callbacks.

## 2. Every feature module has the same two parts

| Part | What it is |
|------|------------|
| `layout` | A list (or function) of Dash components: usually a `dcc.Graph` with a fixed `id`, wrapped in `dcc.Loading`, plus status/note `html.Div`s. Example: `features/agreement_graph.py` (bottom of file). |
| `register_callbacks(...)` | Defines the `@callback`s that take the filter inputs and return a figure plus status text. |

The page imports the module, embeds `module.layout`, and calls `module.register_callbacks()` at
import time (`trends_page.py`, bottom of the "Wire up callbacks" block):

```python
filters.register_callbacks()
resolution_list.register_callbacks()
agreement_choropleth.register_callbacks(data.query_engine)
agreement_graph.register_callbacks()
agreement_by_subject.register_callbacks(data.query_engine)
multilateral_scatter.register_callbacks(data.query_engine)
wordcloud_interactive.register_callbacks()
```

Note the signatures are **not uniform**: some take `query_engine`, others take nothing and read
`app.data` directly.

## 3. All features share one filter state

`features/filters.py` is the control panel (country, date range, subjects, keyword, comparison
countries, country-filter mode). A single callback collapses all of it into one small
`dcc.Store`:

```
filter-component-filter-store
```

Every feature callback takes this store as an `Input`, usually together with the active tab
(`country-view-tabs`) and any feature-specific control (e.g. a checkbox or dropdown).

Filter values can also come from URL query parameters (`parse_page_query_params`), so a filtered
view is linkable.

## 4. Each callback re-derives its own data

There is deliberately **no central "filtered data" store**. The module docstring in
`features/filtered_resolutions.py` explains why: shipping the filtered table through the browser
cost megabytes per callback, while recomputing it server-side takes ~3-15 ms.

Typical callback body:

```python
@callback(
    Output("my-graph", "figure"),
    Input("filter-component-filter-store", "data"),
    Input("country-view-tabs", "value"),
)
def generate_chart(filter_store, active_tab):
    resolutions = filtered_resolutions.resolutions_for(filter_store, active_tab)
    result = query_engine.query_agreement_between_countries(
        country1, resolution_ids=resolutions["undl_id"].tolist(), average=True
    )
    ...  # build a Plotly figure
    return fig, status_msg, note_msg
```

`resolutions_for(filter_data, active_tab)` applies date range, subject hierarchy, country
participation and keyword filters. Two filters are tab-dependent (country participation is
skipped on the word-cloud tab; keyword search only applies to tabs that list resolutions), which
is why the *active* tab is passed in rather than the calling tab's own id.

## 5. Data comes from singletons

`app/data.py` builds one `DataRepository` and one `ResolutionQueryEngine` at import time.
Features access them as `data.query_engine` / `data.<helper>` and never construct their own.
The data layer itself lives in `app/un_data_stream/` (see its README): `data/db.py` reads
Postgres, `data/repository.py` + `processor.py` precompute, `analysis/query_engine.py` answers
queries with vectorised NumPy, and `data/reloader.py` swaps in fresh snapshots in the background.

## 6. Tab gating

Some tabs need prerequisites:

| Tab | Needs |
|-----|-------|
| Agreement Map | a main country |
| Agreement Timeline | main country + comparison country |
| Agreement by Subject | main country + comparison country |

`grey_out_tabs_without_country` in `trends_page.py` watches the filter store, greys out the tabs
that aren't ready, and fills their content `Div`s with either a placeholder message or the real
feature `layout`. So these three tabs render their layout **dynamically**; the other tabs are
static. (`suppress_callback_exceptions=True` is set on the app because of this: the components
don't exist in the initial layout.)

## Adding a new feature

1. Create `app/features/my_feature.py` with a `layout` (including a
   `dcc.Graph(id="my-feature-graph")`) and a `register_callbacks()`.
2. In the callback, take `Input("filter-component-filter-store", "data")`, call
   `filtered_resolutions.resolutions_for(...)` and the query engine, return a Plotly figure.
3. In `trends_page.py`, add a `dcc.Tab` embedding `*my_feature.layout` and call
   `my_feature.register_callbacks()` alongside the others.
4. If it needs a country selected, extend the tab-gating callback.
5. Component ids are global across the whole app: prefix them with the feature name to avoid
   collisions.

## Caveats / inconsistencies

- No enforced interface: `register_callbacks` signatures differ between features.
- A few modules are large (`wordcloud_interactive.py` ~1350 lines, `filters.py` ~980 lines,
  `trends_page.py` ~900 lines), so they're harder to follow than the typical ~150-350 line
  feature.
- `filtered_resolutions.COLUMNS` deliberately limits which columns features see; widening it
  switches on dormant per-country code paths in `resolution_list` and `agreement_choropleth`.
