import React from "react";
import { KeywordWeight } from "../types/analyzer";

interface KeywordWeightChartProps {
  keywords: KeywordWeight[];
}

export const KeywordWeightChart: React.FC<KeywordWeightChartProps> = ({
  keywords,
}) => {
  const maxWeight = Math.max(
    0.01,
    ...keywords.map((k) => Math.max(k.job_weight, k.resume_weight))
  );

  return (
    <section className="panel" aria-label="TF-IDF Keyword Weight Visualizer">
      <h2>TF-IDF Keyword Weights (Job vs. Resume)</h2>
      {keywords.length === 0 ? (
        <p style={{ fontSize: "0.88rem", color: "#6b7280" }}>
          No TF-IDF keyword weights available.
        </p>
      ) : (
        keywords.map((kw) => {
          const jobPct = Math.min(100, (kw.job_weight / maxWeight) * 100);
          const resumePct = Math.min(100, (kw.resume_weight / maxWeight) * 100);

          return (
            <div key={kw.term} className="weight-row">
              <div className="weight-header">
                <strong>{kw.term}</strong>
                <span>
                  Job: {kw.job_weight.toFixed(3)} | Resume:{" "}
                  {kw.resume_weight.toFixed(3)}
                </span>
              </div>
              <div className="mini-bars">
                <div className="mini-bar-row">
                  <span className="mini-bar-label">Job</span>
                  <div className="mini-track">
                    <div
                      className="mini-fill-job"
                      style={{ width: `${jobPct}%` }}
                    />
                  </div>
                </div>
                <div className="mini-bar-row">
                  <span className="mini-bar-label">Resume</span>
                  <div className="mini-track">
                    <div
                      className="mini-fill-resume"
                      style={{ width: `${resumePct}%` }}
                    />
                  </div>
                </div>
              </div>
            </div>
          );
        })
      )}
    </section>
  );
};