import React, { useState } from 'react';
import type { KaplanMeierPoint } from '../types/hr';

interface BarSeriesItem {
  label: string;
  v1: number;
  v2?: number;
  subLabel?: string;
}

export const GroupedBarChart: React.FC<{
  title: string;
  data: BarSeriesItem[];
  name1: string;
  name2?: string;
  targetLine?: number;
  ySuffix?: string;
  height?: number;
}> = ({ title, data, name1, name2, targetLine, ySuffix = '%', height = 260 }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const w = 560;
  const h = height;
  const padL = 42;
  const padR = 16;
  const padT = 22;
  const padB = 46;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const maxY = Math.max(
    100,
    targetLine ?? 0,
    ...data.flatMap((d) => [d.v1, d.v2 ?? 0])
  );
  const step = plotW / Math.max(1, data.length);

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-4">
      <div className="flex items-center justify-between gap-4 mb-3">
        <h4 className="text-sm font-semibold text-slate-900">{title}</h4>
        <div className="flex items-center gap-4 text-xs text-slate-600 shrink-0">
          <span className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-xs bg-[#0f4c81] inline-block" />
            {name1}
          </span>
          {name2 && (
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-xs bg-[#0d9488] inline-block" />
              {name2}
            </span>
          )}
        </div>
      </div>
      <div className="relative">
        <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto overflow-visible">
          {[0, 25, 50, 75, 100].map((tick) => {
            const y = padT + plotH - (tick / maxY) * plotH;
            return (
              <g key={tick}>
                <line x1={padL} x2={w - padR} y1={y} y2={y} stroke="#e2e8f0" strokeWidth={1} />
                <text
                  x={padL - 6}
                  y={y + 3}
                  textAnchor="end"
                  className="fill-slate-400 text-[10px] font-mono"
                >
                  {tick}
                  {ySuffix}
                </text>
              </g>
            );
          })}
          {targetLine !== undefined && (
            <line
              x1={padL}
              x2={w - padR}
              y1={padT + plotH - (targetLine / maxY) * plotH}
              y2={padT + plotH - (targetLine / maxY) * plotH}
              stroke="#dc2626"
              strokeWidth={1.5}
              strokeDasharray="4 4"
            />
          )}
          {data.map((d, i) => {
            const cx = padL + i * step + step / 2;
            const bw = name2 ? Math.min(20, step * 0.3) : Math.min(34, step * 0.5);
            const h1 = Math.max(0, (d.v1 / maxY) * plotH);
            const h2 = d.v2 !== undefined ? Math.max(0, (d.v2 / maxY) * plotH) : 0;
            return (
              <g
                key={d.label}
                onMouseEnter={() => setHoverIdx(i)}
                onMouseLeave={() => setHoverIdx(null)}
                className="cursor-pointer"
              >
                <rect
                  x={name2 ? cx - bw - 2 : cx - bw / 2}
                  y={padT + plotH - h1}
                  width={bw}
                  height={h1}
                  rx={2}
                  fill="#0f4c81"
                  opacity={hoverIdx === i ? 0.85 : 1}
                />
                {name2 && d.v2 !== undefined && (
                  <rect
                    x={cx + 2}
                    y={padT + plotH - h2}
                    width={bw}
                    height={h2}
                    rx={2}
                    fill="#0d9488"
                    opacity={hoverIdx === i ? 0.85 : 1}
                  />
                )}
                <text
                  x={cx}
                  y={h - 24}
                  textAnchor="middle"
                  className="fill-slate-600 text-[10px]"
                >
                  {d.label.length > 11 ? d.label.slice(0, 10) + '..' : d.label}
                </text>
                {d.subLabel && (
                  <text
                    x={cx}
                    y={h - 11}
                    textAnchor="middle"
                    className="fill-slate-400 text-[9px] font-mono"
                  >
                    {d.subLabel}
                  </text>
                )}
              </g>
            );
          })}
        </svg>
        {hoverIdx !== null && data[hoverIdx] && (
          <div className="mt-1 text-xs text-slate-700 font-mono-num bg-slate-50 border border-slate-200 rounded px-2.5 py-1 inline-block">
            {data[hoverIdx].label}: {name1} {data[hoverIdx].v1.toFixed(1)}
            {ySuffix}
            {name2 && data[hoverIdx].v2 !== undefined
              ? ` · ${name2} ${data[hoverIdx].v2!.toFixed(1)}${ySuffix}`
              : ''}
          </div>
        )}
      </div>
    </div>
  );
};

export const HorizontalBarChart: React.FC<{
  title: string;
  items: { label: string; value: number; note?: string }[];
  color?: string;
  valueSuffix?: string;
}> = ({ title, items, color = '#0f4c81', valueSuffix = '' }) => {
  const maxVal = Math.max(0.001, ...items.map((i) => i.value));
  return (
    <div className="bg-white border border-slate-200 rounded-lg p-4">
      <h4 className="text-sm font-semibold text-slate-900 mb-3">{title}</h4>
      {items.length === 0 ? (
        <p className="text-xs text-slate-500">No observations in selected filter.</p>
      ) : (
        <div className="space-y-2.5">
          {items.map((item) => {
            const pct = Math.max(2, (item.value / maxVal) * 100);
            return (
              <div key={item.label} className="space-y-1">
                <div className="flex items-center justify-between text-xs gap-2">
                  <span className="text-slate-700 truncate">{item.label}</span>
                  <span className="font-mono-num text-slate-900 font-medium shrink-0">
                    {item.value}
                    {valueSuffix}
                    {item.note ? ` · ${item.note}` : ''}
                  </span>
                </div>
                <div className="w-full h-2 bg-slate-100 rounded-sm overflow-hidden">
                  <div
                    className="h-full rounded-sm transition-all"
                    style={{ width: `${pct}%`, backgroundColor: color }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};

export const KaplanMeierChart: React.FC<{
  title: string;
  series: { name: string; color: string; points: KaplanMeierPoint[] }[];
}> = ({ title, series }) => {
  const [hoverDay, setHoverDay] = useState<number | null>(null);
  const w = 640;
  const h = 270;
  const padL = 44;
  const padR = 20;
  const padT = 18;
  const padB = 34;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const toX = (day: number) => padL + (day / 90) * plotW;
  const toY = (pct: number) => padT + ((100 - Math.max(50, pct)) / 50) * plotH;

  const buildStepPath = (pts: KaplanMeierPoint[]) => {
    if (pts.length === 0) return '';
    let d = `M ${toX(pts[0].day).toFixed(1)} ${toY(pts[0].survivalPct).toFixed(1)}`;
    for (let i = 1; i < pts.length; i++) {
      d += ` H ${toX(pts[i].day).toFixed(1)} V ${toY(pts[i].survivalPct).toFixed(1)}`;
    }
    return d;
  };

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-4">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
        <h4 className="text-sm font-semibold text-slate-900">{title}</h4>
        <div className="flex flex-wrap items-center gap-3 text-xs text-slate-600">
          {series.map((s) => (
            <span key={s.name} className="flex items-center gap-1.5">
              <span className="w-3 h-0.5 inline-block" style={{ backgroundColor: s.color }} />
              {s.name}
            </span>
          ))}
        </div>
      </div>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="w-full h-auto"
        onMouseMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const relX = ((e.clientX - rect.left) / rect.width) * w;
          const day = Math.round(((relX - padL) / plotW) * 90);
          if (day >= 0 && day <= 90) setHoverDay(day);
          else setHoverDay(null);
        }}
        onMouseLeave={() => setHoverDay(null)}
      >
        {[50, 60, 70, 80, 90, 100].map((tick) => {
          const y = toY(tick);
          return (
            <g key={tick}>
              <line x1={padL} x2={w - padR} y1={y} y2={y} stroke="#e2e8f0" strokeWidth={1} />
              <text x={padL - 6} y={y + 3} textAnchor="end" className="fill-slate-400 text-[10px] font-mono">
                {tick}%
              </text>
            </g>
          );
        })}
        {[0, 15, 30, 45, 60, 75, 90].map((d) => (
          <text
            key={d}
            x={toX(d)}
            y={h - 10}
            textAnchor="middle"
            className="fill-slate-500 text-[10px] font-mono"
          >
            Day {d}
          </text>
        ))}
        {series.map((s) => (
          <path
            key={s.name}
            d={buildStepPath(s.points)}
            fill="none"
            stroke={s.color}
            strokeWidth={s.name.startsWith('All') ? 2.5 : 1.5}
          />
        ))}
        {hoverDay !== null && (
          <line
            x1={toX(hoverDay)}
            x2={toX(hoverDay)}
            y1={padT}
            y2={padT + plotH}
            stroke="#94a3b8"
            strokeDasharray="3 3"
          />
        )}
      </svg>
      {hoverDay !== null && series[0] && (
        <div className="mt-1 text-xs font-mono-num text-slate-700 bg-slate-50 border border-slate-200 rounded px-2.5 py-1 inline-block">
          Day {hoverDay}:{' '}
          {series
            .map((s) => {
              const pt = [...s.points].reverse().find((p) => p.day <= hoverDay) ?? s.points[0];
              return `${s.name} ${pt?.survivalPct.toFixed(1)}%`;
            })
            .join(' · ')}
        </div>
      )}
    </div>
  );
};

export const DonutRiskChart: React.FC<{
  title: string;
  items: { label: string; count: number; color: string }[];
}> = ({ title, items }) => {
  const total = items.reduce((a, b) => a + b.count, 0) || 1;
  let offset = 0;
  const r = 46;
  const circ = 2 * Math.PI * r;

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-4">
      <h4 className="text-sm font-semibold text-slate-900 mb-3">{title}</h4>
      <div className="flex items-center gap-6">
        <svg width="130" height="130" viewBox="0 0 130 130" className="shrink-0">
          {items.map((it) => {
            const frac = it.count / total;
            const dash = frac * circ;
            const el = (
              <circle
                key={it.label}
                cx="65"
                cy="65"
                r={r}
                fill="transparent"
                stroke={it.color}
                strokeWidth="18"
                strokeDasharray={`${dash} ${circ - dash}`}
                strokeDashoffset={-offset}
                transform="rotate(-90 65 65)"
              />
            );
            offset += dash;
            return el;
          })}
          <text x="65" y="63" textAnchor="middle" className="fill-slate-900 text-base font-bold font-mono">
            {total}
          </text>
          <text x="65" y="77" textAnchor="middle" className="fill-slate-500 text-[10px]">
            Evaluated
          </text>
        </svg>
        <div className="space-y-2 flex-1">
          {items.map((it) => (
            <div key={it.label} className="flex items-center justify-between text-xs">
              <span className="flex items-center gap-2 text-slate-700">
                <span className="w-2.5 h-2.5 rounded-xs inline-block" style={{ backgroundColor: it.color }} />
                {it.label}
              </span>
              <span className="font-mono-num text-slate-900 font-medium">
                {it.count} ({((it.count / total) * 100).toFixed(1)}%)
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};

export const ScatterExperienceChart: React.FC<{
  title: string;
  points: { x: number; y: number; status: string; label: string }[];
}> = ({ title, points }) => {
  const w = 560;
  const h = 250;
  const padL = 40;
  const padR = 16;
  const padT = 18;
  const padB = 34;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const colorMap: Record<string, string> = {
    'On Track': '#16a34a',
    'Partial Gaps': '#d97706',
    'Critical Attention': '#dc2626',
  };

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <h4 className="text-sm font-semibold text-slate-900">{title}</h4>
        <div className="flex items-center gap-3 text-xs text-slate-600">
          {Object.entries(colorMap).map(([lbl, col]) => (
            <span key={lbl} className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full inline-block" style={{ backgroundColor: col }} />
              {lbl}
            </span>
          ))}
        </div>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto">
        {[1, 2, 3, 4, 5].map((yVal) => {
          const y = padT + plotH - ((yVal - 1) / 4) * plotH;
          return (
            <g key={yVal}>
              <line x1={padL} x2={w - padR} y1={y} y2={y} stroke="#e2e8f0" />
              <text x={padL - 6} y={y + 3} textAnchor="end" className="fill-slate-400 text-[10px] font-mono">
                {yVal}.0
              </text>
            </g>
          );
        })}
        {[0, 25, 50, 75, 100].map((xVal) => (
          <text
            key={xVal}
            x={padL + (xVal / 100) * plotW}
            y={h - 10}
            textAnchor="middle"
            className="fill-slate-400 text-[10px] font-mono"
          >
            {xVal}%
          </text>
        ))}
        {points.map((pt, idx) => (
          <circle
            key={idx}
            cx={padL + (Math.min(100, Math.max(0, pt.x)) / 100) * plotW}
            cy={padT + plotH - ((Math.min(5, Math.max(1, pt.y)) - 1) / 4) * plotH}
            r={3.5}
            fill={colorMap[pt.status] ?? '#0f4c81'}
            opacity={0.78}
          >
            <title>{pt.label}</title>
          </circle>
        ))}
      </svg>
    </div>
  );
};

export const CorrelationHeatmap: React.FC<{
  title: string;
  labels: string[];
  matrix: number[][];
}> = ({ title, labels, matrix }) => {
  const cellColor = (v: number) => {
    if (v >= 0) {
      const alpha = Math.min(0.85, Math.abs(v) * 0.85);
      return `rgba(15, 76, 129, ${alpha.toFixed(2)})`;
    }
    const alpha = Math.min(0.85, Math.abs(v) * 0.85);
    return `rgba(220, 38, 38, ${alpha.toFixed(2)})`;
  };

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-4 overflow-x-auto">
      <h4 className="text-sm font-semibold text-slate-900 mb-3">{title}</h4>
      <table className="w-full text-[11px] border-collapse">
        <thead>
          <tr>
            <th className="p-1.5 text-left text-slate-500 font-medium" />
            {labels.map((l) => (
              <th key={l} className="p-1.5 text-center text-slate-600 font-medium whitespace-nowrap">
                {l}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {labels.map((rowLbl, i) => (
            <tr key={rowLbl}>
              <td className="p-1.5 text-slate-700 font-medium whitespace-nowrap">{rowLbl}</td>
              {matrix[i].map((val, j) => (
                <td
                  key={`${i}-${j}`}
                  className={`p-1.5 text-center font-mono-num border border-white ${
                    Math.abs(val) > 0.45 ? 'text-white font-semibold' : 'text-slate-900'
                  }`}
                  style={{ backgroundColor: cellColor(val) }}
                >
                  {val.toFixed(2)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
};
