"use client";
import { memo, useEffect, useRef } from "react";
import { init, use } from "echarts/core";
import { LineChart, BarChart } from "echarts/charts";
import {
  GridComponent,
  TooltipComponent,
  LegendComponent,
  AriaComponent,
} from "echarts/components";
import { SVGRenderer } from "echarts/renderers";
use([
  LineChart,
  BarChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  AriaComponent,
  SVGRenderer,
]);
function Chart({
  labels,
  series,
  bars = false,
  dark,
}: {
  labels: string[];
  series: Record<string, number[]>;
  bars?: boolean;
  dark: boolean;
}) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = ref.current!,
      c = init(el, undefined, { renderer: "svg" });
    const ink = dark ? "#b6c6df" : "#52647e";
    c.setOption({
      aria: { enabled: true },
      animation: !matchMedia("(prefers-reduced-motion: reduce)").matches,
      color: dark ? ["#a898ff", "#46dec3"] : ["#624ce6", "#078873"],
      tooltip: {
        trigger: "axis",
        renderMode: "richText",
        confine: true,
        valueFormatter: (n: number) => (100 * n).toFixed(1) + "%",
      },
      legend: { top: 0, left: 0, textStyle: { color: ink } },
      grid: { left: 48, right: 20, top: 52, bottom: 34 },
      xAxis: {
        type: "category",
        data: labels,
        axisLabel: {
          color: ink,
          width: 75,
          overflow: "truncate",
          hideOverlap: true,
        },
        axisTick: { show: false },
      },
      yAxis: {
        type: "value",
        min: 0,
        max: bars ? undefined : 1,
        axisLabel: {
          color: ink,
          formatter: (n: number) => Math.round(100 * n) + "%",
        },
        splitLine: { lineStyle: { color: dark ? "#2c3b52" : "#e6ebf5" } },
      },
      series: Object.entries(series).map(([name, data]) => ({
        name,
        data,
        type: bars ? "bar" : "line",
        symbolSize: 5,
        lineStyle: { width: 3 },
        itemStyle: { borderRadius: [4, 4, 0, 0] },
        areaStyle: bars ? undefined : { opacity: 0.06 },
      })),
    });
    const observer = new ResizeObserver(() => c.resize());
    observer.observe(el);
    return () => {
      observer.disconnect();
      c.dispose();
    };
  }, [labels, series, bars, dark]);
  return <div ref={ref} className="h-80 min-w-0" />;
}

// Parent renders also update timestamps and connection state. Keep chart interaction
// state while plotted values stay the same.
export default memo(
  Chart,
  (a, b) =>
    a.dark === b.dark &&
    a.bars === b.bars &&
    JSON.stringify(a.labels) === JSON.stringify(b.labels) &&
    JSON.stringify(a.series) === JSON.stringify(b.series),
);
