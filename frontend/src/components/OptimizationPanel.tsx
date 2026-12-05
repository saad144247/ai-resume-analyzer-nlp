import React from "react";
import { RecommendationItem } from "../types/analyzer";

interface OptimizationPanelProps {
  recommendations: RecommendationItem[];
  resumeTokens: string[];
  jobTokens: string[];
}

export const OptimizationPanel: React.FC<OptimizationPanelProps> = ({
  recommendations,
  resumeTokens,
  jobTokens,
}) => {
  return (
    <section className="panel" aria-label="Resume Optimization Recommendations">
      <h2>Actionable Optimization Recommendations</h2>
      {recommendations.length === 0 ? (
        <p style={{ fontSize: "0.88rem", color: "#065f46" }}>
          No missing high-weight terms detected for the top ranked features.
        </p>
      ) : (
        <div className="rec-list">
          {recommendations.map((rec) => (
            <div key={rec.term} className="rec-item">
              <div className="rec-top">
                <span>
                  {rec.term} (Section: {rec.target_section})
                </span>
                <span>Weight: {rec.job_weight.toFixed(3)}</span>
              </div>
              <p>{rec.suggestion}</p>
            </div>
          ))}
        </div>
      )}

      <h3>Sample Preprocessed Tokens (Resume)</h3>
      <p style={{ fontSize: "0.82rem", color: "#4b5563", wordBreak: "break-word" }}>
        {resumeTokens.join(", ") || "None"}
      </p>

      <h3>Sample Preprocessed Tokens (Job Description)</h3>
      <p style={{ fontSize: "0.82rem", color: "#4b5563", wordBreak: "break-word" }}>
        {jobTokens.join(", ") || "None"}
      </p>
    </section>
  );
};