/** ECharts, registered piecewise so only what the app draws ends up in the bundle. */
import { BarChart, HeatmapChart, LineChart, MapChart, ScatterChart } from 'echarts/charts'
import {
  GeoComponent,
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  TooltipComponent,
  VisualMapContinuousComponent,
} from 'echarts/components'
import * as echarts from 'echarts/core'
import { SVGRenderer } from 'echarts/renderers'
import { geoRobinson } from 'd3-geo-projection'
import type { FeatureCollection } from 'geojson'

echarts.use([
  BarChart,
  HeatmapChart,
  LineChart,
  MapChart,
  ScatterChart,
  GeoComponent,
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  TooltipComponent,
  VisualMapContinuousComponent,
  SVGRenderer,
])

export { echarts }

const robinson = geoRobinson()
export const mapProjection = {
  project: (point: number[]) => robinson(point as [number, number]) as number[],
  unproject: (point: number[]) => robinson.invert!(point as [number, number]) as number[],
}

let worldLoading: Promise<void> | null = null

/** Register the world map once (public/geo/world.json, built by web/scripts/build_world_geo.py). */
export function loadWorld(): Promise<void> {
  worldLoading ??= fetch(`${import.meta.env.BASE_URL}geo/world.json`)
    .then((response) => response.json() as Promise<FeatureCollection>)
    .then((world) => {
      // Antarctica has no vote and takes a fifth of the canvas.
      world.features = world.features.filter((f) => f.properties?.iso3 !== 'ATA')
      echarts.registerMap('world', world as never)
    })
  return worldLoading
}
