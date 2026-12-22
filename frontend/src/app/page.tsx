import { Chat } from "@/components/Chat";

export default function Home() {
  return (
    <div className="flex h-screen flex-col overflow-hidden">
      <header className="shrink-0">
        <div className="mx-auto flex max-w-3xl items-center px-6 py-4">
          <span className="font-[family-name:var(--font-display)] text-base font-extrabold tracking-[-0.01em] text-ink">
            Flat Check
          </span>
        </div>
      </header>

      <main className="mx-auto flex min-h-0 w-full max-w-3xl flex-1 flex-col">
        <Chat />
      </main>
    </div>
  );
}
