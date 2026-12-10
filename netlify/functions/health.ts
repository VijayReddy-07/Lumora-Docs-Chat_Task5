import type { Config } from "@netlify/functions";

export default async () => Response.json({ status: "ok" });

export const config: Config = { path: "/api/health" };
