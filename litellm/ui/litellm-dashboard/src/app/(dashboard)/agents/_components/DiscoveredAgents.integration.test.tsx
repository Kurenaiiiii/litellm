import { fireEvent, screen } from "@testing-library/react";
import { renderWithProviders as render } from "@/../tests/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";
import { DiscoveredAgents } from "./DiscoveredAgents";

const source = { source_id: "east", name: "Finance", scope: "production", state: "active" };
const agent = { source_id: "east", external_id: "cloud-id", name: "Billing", registration: "Registered as Support" };
const first = { sources: [source], rows: [agent], covered: 1, configured: 1, count: 26, next: "cursor" };

const empty = { ...first, rows: [], count: 0, next: null };

function openInventory(canWrite = false, searchParams = "") {
  const request = vi.fn<typeof fetch>().mockResolvedValueOnce(Response.json(first));
  vi.stubGlobal("fetch", request);
  render(<DiscoveredAgents token="test-token" canWrite={canWrite} />, { searchParams });
  return request;
}

afterEach(() => vi.unstubAllGlobals());

describe("Discovered agents", () => {
  it("distinguishes pending inventory from a completed empty scan", async () => {
    const request = openInventory();
    await screen.findByText("Billing");
    const refresh = screen.getByRole("button", { name: "Refresh" });
    request.mockResolvedValueOnce(
      Response.json({ ...empty, covered: 0, sources: [{ ...source, stale: "Pending first scan" }] }),
    );
    fireEvent.click(refresh);
    expect(await screen.findByText("No fresh scan results yet.")).toBeVisible();
    expect(screen.queryByText("No agents in this view")).not.toBeInTheDocument();
    request.mockResolvedValueOnce(Response.json(empty));
    fireEvent.click(refresh);
    expect(await screen.findByText("No agents in this view")).toBeVisible();
  });

  it("explains retained rows when no source is fresh", async () => {
    const request = openInventory(false, "?agentState=missing");
    await screen.findByText("Billing");
    request.mockResolvedValueOnce(Response.json({ ...first, count: 0, covered: 0 }));
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    expect(await screen.findByText("No fresh sources. Showing the last known inventory.")).toBeVisible();
    expect(screen.getByText("Billing")).toBeVisible();
  });

  it("restores the selected source, membership and cursor from the URL", async () => {
    const request = openInventory(false, "?agentSource=east&agentState=missing&agentCursor=page2");
    expect(await screen.findByText("Billing")).toBeVisible();
    expect(request.mock.calls[0][0]).toContain("source_id=east");
    expect(request.mock.calls[0][0]).toContain("state=missing");
    expect(request.mock.calls[0][0]).toContain("cursor=page2");
  });

  it("keeps rows on a transient error and clears them on access loss", async () => {
    const request = openInventory();
    expect(await screen.findByText("Billing")).toBeVisible();
    expect(screen.queryByRole("button", { name: "Sync" })).not.toBeInTheDocument();
    const refresh = screen.getByRole("button", { name: "Refresh" });
    request.mockResolvedValueOnce(Response.json({}, { status: 503 }));
    fireEvent.click(refresh);
    expect(await screen.findByText("Discovery unavailable. Refresh to retry.")).toBeVisible();
    expect(screen.getByText("Registered as Support")).toBeVisible();
    request.mockResolvedValueOnce(Response.json({}, { status: 403 }));
    fireEvent.click(refresh);
    expect(await screen.findByRole("alert")).toHaveTextContent("Access unavailable");
    expect(screen.queryByText("Billing")).not.toBeInTheDocument();
  });

  it("retries the same cursor immediately after a temporary page failure", async () => {
    const request = openInventory();
    const next = await screen.findByRole("button", { name: "Next" });
    request.mockResolvedValueOnce(Response.json({}, { status: 503 }));
    fireEvent.click(next);
    expect(await screen.findByText("Discovery unavailable. Refresh to retry.")).toBeVisible();
    expect(screen.getByText("Billing")).toBeVisible();
    request.mockResolvedValueOnce(Response.json({ ...first, rows: [{ ...agent, name: "Last" }], next: null }));
    fireEvent.click(next);
    expect(await screen.findByText("Last")).toBeVisible();
    expect(request.mock.calls[2][0]).toContain("cursor=cursor");
  });

  it("keeps keyboard focus on Next when the last page arrives", async () => {
    const request = openInventory();
    const next = await screen.findByRole("button", { name: "Next" });
    request.mockResolvedValueOnce(Response.json({ ...first, rows: [{ ...agent, name: "Last" }], next: null }));
    next.focus();
    fireEvent.click(next);
    expect(await screen.findByText("Last")).toBeVisible();
    expect(next).toHaveFocus();
    expect(next).toHaveAttribute("aria-disabled", "true");
  });

  it("restores the snapshot warning when source health recovers", async () => {
    const request = openInventory();
    const next = await screen.findByRole("button", { name: "Next" });
    request
      .mockResolvedValueOnce(Response.json({}, { status: 409 }))
      .mockResolvedValueOnce(Response.json({}, { status: 503 }));
    fireEvent.click(next);
    expect(await screen.findByText("Discovery unavailable. Refresh to retry.")).toBeVisible();
    request.mockResolvedValueOnce(Response.json({ sources: [{ ...source, name: "Accounts" }], stopped: false }));
    fireEvent(document, new Event("visibilitychange"));
    expect(await screen.findByText("Inventory changed. Refresh to continue.")).toBeVisible();
    expect(screen.queryByText("Discovery unavailable. Refresh to retry.")).not.toBeInTheDocument();
    expect(next).toBeDisabled();
  });

  it("refreshes from the first page after a snapshot conflict", async () => {
    const request = openInventory();
    const next = await screen.findByRole("button", { name: "Next" });
    request
      .mockResolvedValueOnce(Response.json({}, { status: 409 }))
      .mockResolvedValueOnce(Response.json({ sources: [source], stopped: false }));
    fireEvent.click(next);
    expect(await screen.findByText("Inventory changed. Refresh to continue.")).toBeVisible();
    expect(next).toBeDisabled();
    expect(request.mock.calls[1][0]).toContain("cursor=cursor");
    request.mockResolvedValueOnce(Response.json(empty));
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    expect(await screen.findByText("No agents in this view")).toBeVisible();
    expect(request.mock.calls.at(-1)?.[0]).not.toContain("cursor=");
  });
});
