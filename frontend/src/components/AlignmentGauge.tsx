import React from "react";

interface AlignmentGaugeProps {
  alignmentScore: number;
  cosineSimilarity: number;
  matchedTerms: string[];
  missingTerms: string[];
}

export const AlignmentGauge: React.FC<AlignmentGaugeProps> = ({
  alignmentScore,
  cosineSimilarity,
  matchedTerms,
  missingTerms,
}) => {
  const clamped = Math.max(0, Math.min(100, alignmentScore));

  return (
    <section className="panel" aria-label="Role Alignment Gauge">
      <h2>Role-Alignment Gauge</h2>
      <div className="gauge-wrapper">
        <div className="gauge-bar-track">
          <div
            className="gauge-bar-fill"
            style={{ width: `${clamped}%` }}
          />
        </div>
        <div className="gauge-score">{clamped.toFixed(1)}%</div>
      </div>
      <p style={{ marginTop: "10px", fontSize: "0.88rem", color: "#4b5563" }}>
        TF-IDF Cosine Similarity: <strong>{cosineSimilarity.toFixed(4)}</strong>
      </p>

      <h3>Matched Job Terms ({matchedTerms.length})</h3>
      {matchedTerms.length === 0 ? (
        <p style={{ fontSize: "0.88rem", color: "#6b7280" }}>
          No direct high-weight term overlaps found yet.
        </p>
      ) : (
        <ul className="tag-list">
          {matchedTerms.slice(0, 12).map((term) => (
            <li key={term} className="tag tag-matched">
              {term}
            </li>
          ))}
        </ul>
      )}

      <h3>Missing High-Weight Terms ({missingTerms.length})</h3>
      {missingTerms.length === 0 ? (
        <p style={{ fontSize: "0.88rem", color: "#065f46" }}>
          All top job terms appear in your resume.
        </p>
      ) : (
        <ul className="tag-list">
          {missingTerms.slice(0, 12).map((term) => (
            <li key={term} className="tag tag-missing">
              {term}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
};