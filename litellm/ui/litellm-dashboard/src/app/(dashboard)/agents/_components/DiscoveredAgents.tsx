import { parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";
import type { components } from "@/lib/http/schema";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { getGlobalLitellmHeaderName, getProxyBaseUrl } from "@/components/networking";
import { ApiError, createApiClient } from "@/lib/http/client";
import { Button } from "@/components/ui/button";

const client = createApiClient({
  getBaseUrl: () => getProxyBaseUrl(),
  getAuthHeaderName: () => getGlobalLitellmHeaderName(),
});
const base = "/v1/agents/discovery";
const revokedAccess = (error: unknown) => error instanceof ApiError && [401, 403, 404].includes(error.status);

type Inventory = components["schemas"]["DiscoveryInventory"];

const filters = {
  agentSource: parseAsString.withDefault(""),
  agentState: parseAsStringLiteral(["listed", "missing"] as const).withDefault("listed"),
  agentCursor: parseAsString.withDefault(""),
};

export function DiscoveredAgents({ token }: { token: string; canWrite: boolean }) {
  const { t } = useTranslation();
  const [{ agentSource: source, agentState: state, agentCursor: cursor }, setFilters] = useQueryStates(filters);
  const [refresh, setRefresh] = useState(0);
  const [page, setPage] = useState<Inventory>();
  const [notice, setNotice] = useState("");
  const [advancing, setAdvancing] = useState(false);
  const [changed, setChanged] = useState(false);
  const [revoked, setRevoked] = useState(false);

  function revoke() {
    setPage(undefined);
    setRevoked(true);
  }

  useEffect(() => {
    if (revoked) return;
    const controller = new AbortController();
    const { signal } = controller;
    const query = { state, source_id: source || undefined, cursor: cursor || undefined };
    let loading = false;
    async function load() {
      if (loading || signal.aborted) return;
      loading = true;
      try {
        const options = { accessToken: token, signal };
        if (changed) {
          const health = await client.get<Pick<Inventory, "sources" | "stopped">>(base + "/sources", options);
          if (!signal.aborted) {
            setPage((old) => old && { ...old, ...health });
            setNotice(t("agents.discovery.changed"));
          }
          return;
        }
        const data = await client.get<Inventory>(base + "/inventory", { ...options, query });
        if (!signal.aborted) {
          setPage(data);
          setNotice("");
        }
      } catch (error) {
        if (signal.aborted) return;
        if (revokedAccess(error)) return revoke();
        if (error instanceof ApiError && error.status === 409) {
          setPage(
            (old) =>
              old && {
                ...old,
                rows: old.rows.map((row) =>
                  row.registration === "No matching registration"
                    ? { ...row, registration: t("agents.discovery.unknown") }
                    : row,
                ),
              },
          );
          setChanged(true);
          setNotice(t("agents.discovery.changed"));
          return;
        }
        setNotice(t("agents.discovery.unavailable"));
      } finally {
        loading = false;
        if (!signal.aborted) setAdvancing(false);
      }
    }
    void load();
    function refreshVisible() {
      if (!document.hidden) void load();
    }
    const timer = setInterval(refreshVisible, 10000);
    document.addEventListener("visibilitychange", refreshVisible);
    return () => {
      document.removeEventListener("visibilitychange", refreshVisible);
      controller.abort();
      clearInterval(timer);
    };
  }, [token, source, state, cursor, refresh, t, changed, revoked]);

  function startOver() {
    setNotice("");
    void setFilters({ agentCursor: null });
    setChanged(false);
    setRefresh((value) => value + 1);
  }

  function nextPage() {
    setAdvancing(true);
    if (cursor === page?.next) {
      setRefresh((value) => value + 1);
    } else {
      void setFilters({ agentCursor: page?.next ?? null });
    }
  }

  function coverage() {
    if (!page) return t("agents.discovery.loading");
    if (!page.covered && page.configured) {
      return t(page.rows.length ? "agents.discovery.staleInventory" : "agents.discovery.noFreshResults");
    }
    return t(state === "listed" ? "agents.discovery.coverage" : "agents.discovery.missingCoverage", {
      count: page.count,
      covered: page.covered,
      total: page.configured,
    });
  }

  if (revoked) return <p role="alert">{t("agents.discovery.revoked")}</p>;
  const showPagination = page && (page.next || cursor);
  return (
    <section className="space-y-4">
      <Button variant="outline" onClick={startOver}>
        {t("agents.discovery.refresh")}
      </Button>
      <p role="status">{notice || coverage()}</p>
      {page && (
        <table className="w-full table-fixed text-left [overflow-wrap:anywhere]">
          <thead>
            <tr>
              <th>{t("agents.discovery.agent")}</th>
              <th>{t("agents.discovery.source")}</th>
              <th>{t("agents.discovery.registration")}</th>
            </tr>
          </thead>
          <tbody>
            {page.rows.map((row) => (
              <tr key={JSON.stringify([row.source_id, row.external_id])}>
                <td>{row.name}</td>
                <td>{page.sources.find((s) => s.source_id === row.source_id)?.name}</td>
                <td>{row.registration}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {page?.rows.length === 0 && page.covered === page.configured && <p>{t("agents.discovery.empty")}</p>}
      {showPagination && (
        <Button
          disabled={changed || advancing || !page.next}
          focusableWhenDisabled={advancing || !page.next}
          onClick={nextPage}
        >
          {t("agents.discovery.next")}
        </Button>
      )}
    </section>
  );
}
