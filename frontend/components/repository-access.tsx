"use client";

import { useEffect, useState } from "react";

import { Card } from "@/components/ui/card";
import { apiDelete, apiGet, apiPatch, apiPost, browserIdentity, type BrowserIdentity } from "@/lib/api";

type ShareRole = "viewer" | "developer" | "maintainer";
type Member = { user_id: string; role: ShareRole | "owner" };

const roles: { value: ShareRole; label: string }[] = [
  { value: "viewer", label: "Viewer · 查看" },
  { value: "developer", label: "Developer · 使用 Agent" },
  { value: "maintainer", label: "Maintainer · 同步和确认草稿" },
];

export function RepositoryAccess({ repoId, role, onJoined }: {
  repoId: string;
  role?: Member["role"];
  onJoined: (id: string) => Promise<void>;
}) {
  const [identity, setIdentity] = useState<BrowserIdentity>();
  const [members, setMembers] = useState<Member[]>([]);
  const [inviteRole, setInviteRole] = useState<ShareRole>("developer");
  const [inviteLink, setInviteLink] = useState("");
  const [incoming, setIncoming] = useState("");
  const [credential, setCredential] = useState("");
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);

  const owner = role === "owner";
  const endpoint = `/api/repos/${repoId}`;

  useEffect(() => {
    const invitation = new URLSearchParams(location.hash.slice(1)).get("invite");
    if (invitation) setIncoming(invitation);
    browserIdentity().then(setIdentity).catch((error) => setNotice(error.message));
  }, []);

  useEffect(() => {
    setInviteLink("");
    setMembers([]);
    if (!repoId || !owner) return;
    let ignore = false;
    apiGet<Member[]>(`${endpoint}/members`).then((rows) => {
      if (!ignore) setMembers(rows);
    }).catch((error) => {
      if (!ignore) setNotice(error.message);
    });
    return () => { ignore = true; };
  }, [repoId, owner, endpoint]);

  async function perform(action: () => Promise<void>) {
    setBusy(true);
    setNotice("");
    try {
      await action();
    } catch (error) {
      setNotice(error instanceof Error ? error.message : String(error));
    } finally {
      setBusy(false);
    }
  }

  async function saveCredential(token: string | null) {
    const next = await apiPatch<BrowserIdentity>("/api/identity/github-credential", { token });
    setIdentity(next);
    setCredential("");
    setNotice(token ? "已保存个人 GitHub 凭据。" : "已移除个人 GitHub 凭据。");
  }

  return (
    <Card className="mt-4 space-y-4">
      <h2 className="font-semibold text-ink">仓库访问</h2>
      <div className="flex flex-wrap items-end gap-2">
        <label className="grid gap-1 text-sm">
          个人 GitHub 凭据 {identity?.has_github_credential ? "（已配置）" : ""}
          <input value={credential} onChange={(event) => setCredential(event.target.value)}
            type="password" autoComplete="new-password" placeholder="确认 GitHub 草稿时使用"
            className="rounded-md border border-line px-2 py-1" />
        </label>
        <button disabled={busy || !credential.trim()} onClick={() => perform(() => saveCredential(credential.trim()))}>保存</button>
        {identity?.has_github_credential && <button disabled={busy} onClick={() => perform(() => saveCredential(null))}>移除</button>}
      </div>
      {incoming && <button disabled={busy} className="rounded-md bg-accent px-3 py-1 text-sm text-white"
        onClick={() => perform(async () => {
          const joined = await apiPost<{ repo_id: string }>("/api/invites/accept", { token: incoming });
          history.replaceState(null, "", location.pathname + location.search);
          setIncoming("");
          await onJoined(joined.repo_id);
          setNotice("已加入仓库。");
        })}>接受仓库邀请</button>}
      {owner && repoId && (
        <section className="space-y-2 border-t border-line pt-3">
          <h3 className="text-sm font-medium">成员管理</h3>
          <div className="flex flex-wrap items-center gap-2">
            <select aria-label="邀请角色" value={inviteRole} onChange={(event) => setInviteRole(event.target.value as ShareRole)}>
              {roles.map(({ value, label }) => <option key={value} value={value}>{label}</option>)}
            </select>
            <button disabled={busy} onClick={() => perform(async () => {
              const { token } = await apiPost<{ token: string }>(`${endpoint}/invites`, { role: inviteRole });
              setInviteLink(`${location.origin}${location.pathname}#invite=${encodeURIComponent(token)}`);
            })}>生成邀请链接</button>
          </div>
          {inviteLink && <input aria-label="24 小时内有效的一次性邀请链接" readOnly value={inviteLink}
            onFocus={(event) => event.target.select()} className="w-full rounded-md border border-line px-2 py-1 text-sm" />}
          <ul className="space-y-2 text-sm">
            {members.map((member) => (
              <li key={member.user_id} className="flex flex-wrap items-center gap-3">
                <span className="font-mono">{member.user_id}</span>
                {member.role === "owner" ? <span>Owner</span> : <>
                  <select aria-label={`成员 ${member.user_id} 的角色`} value={member.role} disabled={busy}
                    onChange={(event) => {
                      const nextRole = event.target.value as ShareRole;
                      void perform(async () => {
                        const updated = await apiPatch<Member>(`${endpoint}/members/${member.user_id}`, { role: nextRole });
                        setMembers((items) => items.map((row) => row.user_id === updated.user_id ? updated : row));
                      });
                    }}>
                    {roles.map(({ value, label }) => <option key={value} value={value}>{label}</option>)}
                  </select>
                  <button disabled={busy} onClick={() => perform(async () => {
                    await apiDelete(`${endpoint}/members/${member.user_id}`);
                    setMembers((items) => items.filter((row) => row.user_id !== member.user_id));
                  })}>移除成员</button>
                </>}
              </li>
            ))}
          </ul>
        </section>
      )}
      {notice && <p role="status" className="text-sm text-slate-700">{notice}</p>}
    </Card>
  );
}
