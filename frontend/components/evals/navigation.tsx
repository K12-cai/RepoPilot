import Link from "next/link";

const pages = [
  { id: "rag", href: "/evals", label: "RAG 评测" },
  { id: "agent", href: "/evals/agent", label: "Agent 评测" },
] as const;

export function EvalNavigation({ active }: { active: "rag" | "agent" }) {
  return (
    <nav aria-label="评测类型" className="mb-4 flex gap-2">
      {pages.map(({ id, href, label }) => (
        <Link key={id} href={href} aria-current={active === id ? "page" : undefined}
          className={`rounded-md border px-4 py-2 text-sm font-medium focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent ${
            active === id ? "border-accent bg-accent text-white" : "border-line bg-white text-slate-700 hover:bg-panel"
          }`}>
          {label}
        </Link>
      ))}
    </nav>
  );
}
