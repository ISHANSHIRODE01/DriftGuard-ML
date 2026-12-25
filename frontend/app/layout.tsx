import "./styles.css";
export const metadata = {
  title: "DriftGuard | Model monitoring",
  description:
    "Explore electricity predictions and compare data distributions.",
};
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
