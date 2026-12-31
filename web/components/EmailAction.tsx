"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { api, ApiError } from "@/lib/api";

export default function EmailAction({ mode }: { mode: "verify" | "reset" }) {
  const initialized = useRef(false);
  const [token, setToken] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [done, setDone] = useState("");
  const verify = mode === "verify";

  useEffect(() => {
    function readLink() {
      const url = new URL(window.location.href);
      // Новые письма передают секрет во фрагменте. Поддерживаем и прежние ссылки.
      const value = new URLSearchParams(url.hash.slice(1)).get("token") ?? url.searchParams.get("token");
      if (initialized.current && !value) return;
      initialized.current = true;
      setDone("");
      setError("");
      setToken(value ?? "");
      if (url.hash || url.search) window.history.replaceState(window.history.state, "", url.pathname);
    }
    readLink();
    window.addEventListener("hashchange", readLink);
    return () => window.removeEventListener("hashchange", readLink);
  }, []);

  const title = verify ? "Подтверждение почты" : token ? "Новый пароль" : "Восстановление доступа";
  const label = verify ? "Подтвердить почту" : token ? "Изменить пароль" : "Отправить ссылку";

  async function submit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy || token === null) return;
    const data = new FormData(event.currentTarget);
    setBusy(true);
    setError("");
    try {
      if (verify) {
        await api.verifyEmail(token);
        setDone("Почта подтверждена.");
      } else if (token) {
        const password = String(data.get("password"));
        if (password !== data.get("repeat")) {
          setError("Пароли не совпадают. Введите их ещё раз.");
          return;
        }
        await api.resetPassword(token, password);
        setDone("Пароль изменён. Войдите с новым паролем.");
      } else {
        await api.requestReset(String(data.get("email")));
        setDone("Если аккаунт с таким адресом есть, мы отправили письмо со ссылкой.");
      }
    } catch (reason) {
      if (reason instanceof ApiError && reason.code === "token_invalid_or_expired") {
        setError(verify ? "Ссылка больше не действует. Проверьте, подтверждена ли почта."
          : "Ссылка больше не действует. Запросите новую.");
        setToken("");
      } else {
        setError(reason instanceof ApiError ? reason.message : "Нет связи с сервером. Попробуйте ещё раз.");
      }
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="container">
      <div className="auth-wrap card">
        <h2>{title}</h2>
        {error && <p className="error" role="alert">{error}</p>}
        {token === null ? <p>Загрузка…</p> : done ? <p role="status">{done}</p>
          : verify && !token ? <p>Откройте ссылку из письма для подтверждения адреса.</p> : (
          <form onSubmit={submit}>
            {verify ? <p>Подтвердите, что это ваша почта.</p> : token ? (
              <>
                <div className="field">
                  <label htmlFor="password">Новый пароль, от 8 до 128 символов</label>
                  <input id="password" name="password" type="password" autoComplete="new-password"
                    minLength={8} maxLength={128} required />
                </div>
                <div className="field">
                  <label htmlFor="repeat">Повторите пароль</label>
                  <input id="repeat" name="repeat" type="password" autoComplete="new-password"
                    minLength={8} maxLength={128} required />
                </div>
              </>
            ) : (
              <div className="field">
                <label htmlFor="email">Электронная почта</label>
                <input id="email" name="email" type="email" autoComplete="email" required />
              </div>
            )}
            <button type="submit" className="primary" disabled={busy}>
              {busy ? "Подождите…" : label}
            </button>
          </form>
        )}
        <p><Link href="/login">Войти</Link></p>
      </div>
    </main>
  );
}
