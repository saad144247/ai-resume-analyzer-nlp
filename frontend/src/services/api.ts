import { AnalyzeRequest, AnalyzeResponse } from "../types/analyzer";

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

export async function analyzeResumeAgainstJob(
  payload: AnalyzeRequest
): Promise<AnalyzeResponse> {
  const response = await fetch(`${API_BASE_URL}/api/analyze`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    let message = `Request failed with status ${response.status}`;
    try {
      const errorData = await response.json();
      if (typeof errorData.detail === "string") {
        message = errorData.detail;
      }
    } catch {
      // Keep fallback status message
    }
    throw new Error(message);
  }

  return (await response.json()) as AnalyzeResponse;
}

export async function extractTextFromPdf(
  file: File
): Promise<{ filename: string; text: string }> {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${API_BASE_URL}/api/extract-pdf`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    let message = `PDF extraction failed with status ${response.status}`;
    try {
      const errorData = await response.json();
      if (typeof errorData.detail === "string") {
        message = errorData.detail;
      }
    } catch {
      // Keep fallback status message
    }
    throw new Error(message);
  }

  return (await response.json()) as { filename: string; text: string };
}