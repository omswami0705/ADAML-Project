// @vitest-environment jsdom
/** Verify the renderer's main workspace interactions without a running backend. */
import { afterEach, expect, test, vi } from "vitest";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { Workspace } from "./Workspace";
import { Conversation } from "./Conversation";
import { CandidateCard, Question } from "./Activity";

afterEach(cleanup);

test("resizes with arrow keys and restores independently collapsed panels", () => {
  render(<Workspace><p>Chat</p><p>Activity</p><p>Data</p></Workspace>);
  const handle = screen.getByRole("separator", { name: "Resize Conversation" });
  fireEvent.keyDown(handle, { key: "ArrowRight" });
  expect(handle.getAttribute("aria-valuenow")).toBe("26");
  fireEvent.click(screen.getByRole("button", { name: "Collapse Conversation" }));
  expect(screen.getByText("Chat").parentElement?.hidden).toBe(true);
  expect(screen.getByText("Activity").parentElement?.hidden).toBe(false);
  fireEvent.click(screen.getByRole("button", { name: "Expand Conversation" }));
  expect(screen.getByText("Chat").parentElement?.hidden).toBe(false);
});

test("submits a trimmed project prompt and supports line breaks", () => {
  const start = vi.fn(async () => false);
  render(<Conversation busy={false} error="" start={start} action={async () => {}} />);
  const field = screen.getByRole("textbox", { name: "Project prompt" });
  fireEvent.change(field, { target: { value: "  Classify Iris  " } });
  fireEvent.keyDown(field, { key: "Enter", shiftKey: true });
  expect(start).not.toHaveBeenCalled();
  fireEvent.keyDown(field, { key: "Enter" });
  expect(start).toHaveBeenCalledWith("Classify Iris");
});

test("requires explicit candidate terms acknowledgment before submission", () => {
  const submit = vi.fn();
  render(<Question pending={{ id: "question", agent: "dataset", kind: "acquisition", question: "Choose a dataset",
    options: [{ candidate_id: "iris", name: "Iris" }] }} busy={false} candidate="" submit={submit} />);
  const question = within(screen.getByRole("region", { name: "Pending question" }));
  fireEvent.change(question.getByRole("combobox"), { target: { value: "iris" } });
  const button = question.getByRole<HTMLButtonElement>("button", { name: "Use selected candidate" });
  expect(button.disabled).toBe(true);
  fireEvent.click(question.getByRole("checkbox"));
  fireEvent.click(button);
  expect(submit).toHaveBeenCalledWith({ approved: true, candidate_id: "iris" });
});

test("labels baseline scores separately from recorded TreeSHAP evidence", () => {
  const { rerender } = render(<CandidateCard candidate={{ id: "iris", metadata: { name: "Iris" }, preliminary_baseline: { score: 70 } }} />);
  expect(screen.getByText(/Rule-based baseline/)).toBeTruthy();
  expect(screen.queryByText(/Explain suitability/)).toBeNull();
  rerender(<CandidateCard candidate={{ id: "iris", metadata: { name: "Iris" }, dspm_prediction: {
    displayed_suitability_score: 66, readiness: "experimental", aggregated_contributions: { rows: 3 },
  } }} />);
  expect(screen.getByText(/DSPM suitability/)).toBeTruthy();
  expect(screen.getByText("Experimental")).toBeTruthy();
  expect(screen.getByRole("button", { name: "Explain suitability" })).toBeTruthy();
});
