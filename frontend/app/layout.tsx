import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "EvoSOP-Agent 透明调试工作台",
  description:
    "基于动态 Wiki 编译与分层上下文治理的自进化企业规则排障工作台（双栏透明调试）",
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="zh-CN">
      <body>{children}</body>
    </html>
  );
}
