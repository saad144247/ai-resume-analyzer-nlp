import React, { useState } from "react";
import { ParsedSections } from "../types/analyzer";

interface SectionParserViewProps {
  sections: ParsedSections;
  technicalEntities: string[];
}

export const SectionParserView: React.FC<SectionParserViewProps> = ({
  sections,
  technicalEntities,
}) => {
  const [showAllExperience, setShowAllExperience] = useState<boolean>(false);

  const visibleExperience = showAllExperience
    ? sections.experience
    : sections.experience.slice(0, 6);

  return (
    <section className="panel" aria-label="Resume Section Parser">
      <div className="panel-heading-row">
        <h2>Resume Sections &amp; Technical Entities</h2>
        {sections.experience.length > 6 && (
          <button
            type="button"
            className="btn-link-inline"
            onClick={() => setShowAllExperience((prev) => !prev)}
          >
            {showAllExperience
              ? "Show Less Experience"
              : `Show All (${sections.experience.length})`}
          </button>
        )}
      </div>

      <h3>Extracted Technical Entities ({technicalEntities.length})</h3>
      {technicalEntities.length === 0 ? (
        <p className="empty-hint">No technical entities detected.</p>
      ) : (
        <ul className="tag-list">
          {technicalEntities.map((entity) => (
            <li key={entity} className="tag">
              {entity}
            </li>
          ))}
        </ul>
      )}

      <h3>Experience ({sections.experience.length})</h3>
      {visibleExperience.length === 0 ? (
        <p className="empty-hint">No dedicated Experience lines parsed.</p>
      ) : (
        <ul className="section-list">
          {visibleExperience.map((item, idx) => (
            <li key={`exp-${idx}`}>{item}</li>
          ))}
        </ul>
      )}

      <h3>Skills ({sections.skills.length})</h3>
      {sections.skills.length === 0 ? (
        <p className="empty-hint">No dedicated Skills lines parsed.</p>
      ) : (
        <ul className="section-list">
          {sections.skills.map((item, idx) => (
            <li key={`skill-${idx}`}>{item}</li>
          ))}
        </ul>
      )}

      <h3>Education ({sections.education.length})</h3>
      {sections.education.length === 0 ? (
        <p className="empty-hint">No dedicated Education lines parsed.</p>
      ) : (
        <ul className="section-list">
          {sections.education.map((item, idx) => (
            <li key={`edu-${idx}`}>{item}</li>
          ))}
        </ul>
      )}
    </section>
  );
};