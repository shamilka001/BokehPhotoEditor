"use client";
import React from "react";

interface SliderInputProps {
  id: string;
  label: string;
  min: number;
  max: number;
  step: number;
  value: number;
  onChange: (v: number) => void;
  formatValue?: (v: number) => string;
  description?: string;
}

export default function SliderInput({
  id,
  label,
  min,
  max,
  step,
  value,
  onChange,
  formatValue,
  description,
}: SliderInputProps) {
  const pct = ((value - min) / (max - min)) * 100;
  const display = formatValue ? formatValue(value) : value.toFixed(step < 1 ? 2 : 0);

  return (
    <div className="slider-group">
      <div className="slider-header">
        <label htmlFor={id} className="slider-label">{label}</label>
        <span className="slider-value">{display}</span>
      </div>
      {description && <p className="slider-description">{description}</p>}
      <div className="slider-track-wrapper">
        <div
          className="slider-fill"
          style={{ width: `${pct}%` }}
        />
        <input
          id={id}
          type="range"
          min={min}
          max={max}
          step={step}
          value={value}
          onChange={(e) => onChange(Number(e.target.value))}
          className="slider-input"
        />
      </div>
    </div>
  );
}
