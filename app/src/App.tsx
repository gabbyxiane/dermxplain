import { useEffect, useRef, useState, type ReactNode } from "react";
import { analyze, checkQuality, ensureModel, type Analysis, type QualityReport } from "./ml/model";
import { useRegisterSW } from "virtual:pwa-register/react";
import { CLASS_INFO, TIER_INFO, className } from "./ml/content";
import { CASE_LIMIT, clearCases, deleteCase, loadCases, nextCaseId, saveCase, type CaseRecord } from "./ml/history";
import { drawOverlay } from "./ml/gradcampp.js";
import { getLang, setLang, t, tr } from "./i18n";

// Resolved against Vite's base path so the app works at / (dev) and /dermxplain/ (GitHub Pages)
const DEMO_IMAGE = `${import.meta.env.BASE_URL}assets/demo-lesion.png`;

type Page = "home" | "assessment" | "history" | "guide";
type Language = "en" | "ceb" | "fil";
type AssessmentStage = "safety" | "capture" | "review" | "result";
type IconName =
  | "home"
  | "scan"
  | "history"
  | "book"
  | "help"
  | "shield"
  | "wifi"
  | "camera"
  | "upload"
  | "arrow"
  | "spark"
  | "chevron"
  | "check"
  | "info"
  | "eye"
  | "close"
  | "lock"
  | "accessibility"
  | "search"
  | "filter"
  | "calendar"
  | "clock"
  | "alert"
  | "download"
  | "language";

const paths: Record<IconName, ReactNode> = {
  home: (
    <>
      <path d="M3 10.8 12 3l9 7.8" />
      <path d="M5 9.5V21h14V9.5M9 21v-7h6v7" />
    </>
  ),
  scan: (
    <>
      <path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3" />
      <circle cx="12" cy="12" r="3.5" />
    </>
  ),
  history: (
    <>
      <path d="M3 12a9 9 0 1 0 3-6.7L3 8" />
      <path d="M3 3v5h5M12 7v5l3 2" />
    </>
  ),
  book: (
    <>
      <path d="M4 4.5A2.5 2.5 0 0 1 6.5 2H11v18H6.5A2.5 2.5 0 0 0 4 22.5zM20 4.5A2.5 2.5 0 0 0 17.5 2H13v18h4.5a2.5 2.5 0 0 1 2.5 2.5z" />
    </>
  ),
  help: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M9.8 9a2.3 2.3 0 1 1 3.5 2c-.8.5-1.3 1-1.3 2M12 17h.01" />
    </>
  ),
  shield: (
    <>
      <path d="M12 3 20 6v5c0 5.1-3.4 8.7-8 10-4.6-1.3-8-4.9-8-10V6z" />
      <path d="m8.5 12 2.2 2.2 4.8-5" />
    </>
  ),
  wifi: (
    <>
      <path d="M5 13a10 10 0 0 1 14 0M8 16a6 6 0 0 1 8 0" />
      <circle cx="12" cy="20" r=".8" fill="currentColor" stroke="none" />
    </>
  ),
  camera: (
    <>
      <path d="M4 7h3l1.5-2h7L17 7h3v12H4z" />
      <circle cx="12" cy="13" r="4" />
    </>
  ),
  upload: (
    <>
      <path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5" />
      <path d="M5 14v5h14v-5" />
    </>
  ),
  arrow: (
    <>
      <path d="M5 12h14M14 7l5 5-5 5" />
    </>
  ),
  spark: (
    <>
      <path d="m12 2 1.4 5.1L18 10l-4.6 2.9L12 18l-1.4-5.1L6 10l4.6-2.9zM19 17l.7 2.3L22 20l-2.3.7L19 23l-.7-2.3L16 20l2.3-.7z" />
    </>
  ),
  chevron: <path d="m8 10 4 4 4-4" />,
  check: <path d="m5 12 4 4L19 6" />,
  info: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 11v6M12 7h.01" />
    </>
  ),
  eye: (
    <>
      <path d="M2.5 12s3.5-6 9.5-6 9.5 6 9.5 6-3.5 6-9.5 6-9.5-6-9.5-6Z" />
      <circle cx="12" cy="12" r="2.5" />
    </>
  ),
  close: <path d="m6 6 12 12M18 6 6 18" />,
  lock: (
    <>
      <rect x="5" y="10" width="14" height="11" rx="2" />
      <path d="M8 10V7a4 4 0 0 1 8 0v3" />
    </>
  ),
  accessibility: (
    <>
      <circle cx="12" cy="4.5" r="2" />
      <path d="M5 8.5c4.5 1.6 9.5 1.6 14 0M12 10v11M8.5 21l3.5-7 3.5 7" />
    </>
  ),
  search: (
    <>
      <circle cx="10.5" cy="10.5" r="6.5" />
      <path d="m16 16 5 5" />
    </>
  ),
  filter: (
    <>
      <path d="M4 6h16M7 12h10M10 18h4" />
    </>
  ),
  calendar: (
    <>
      <rect x="3" y="5" width="18" height="16" rx="2" />
      <path d="M8 3v4M16 3v4M3 10h18" />
    </>
  ),
  clock: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 7v5l3 2" />
    </>
  ),
  alert: (
    <>
      <path d="M12 3 2.8 20h18.4z" />
      <path d="M12 9v5M12 17h.01" />
    </>
  ),
  download: (
    <>
      <path d="M12 3v12m0 0 4-4m-4 4-4-4" />
      <path d="M4 19v2h16v-2" />
    </>
  ),
  language: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M3 12h18M12 3c2.3 2.5 3.5 5.5 3.5 9S14.3 18.5 12 21M12 3C9.7 5.5 8.5 8.5 8.5 12S9.7 18.5 12 21" />
    </>
  ),
};

function Icon({ name, size = 20 }: { name: IconName; size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {tr(paths[name])}
    </svg>
  );
}

function downloadText(filename: string, content: string) {
  const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

const nav: { id: Page; label: string; short: string; icon: IconName }[] = [
  { id: "home", label: "Home", short: "Home", icon: "home" },
  { id: "assessment", label: "New assessment", short: "Assess", icon: "scan" },
  { id: "history", label: "Case history", short: "History", icon: "history" },
  { id: "guide", label: "Condition guide", short: "Guide", icon: "book" },
];

const localized = {
  en: {
    nav: ["Home", "New assessment", "Case history", "Condition guide"],
    short: ["Home", "Assess", "History", "Guide"],
    offline: "Offline ready",
    heroTag: "Explainable, private, and built for RHUs",
    heroTitle: "Confident skin triage,",
    heroAccent: "even when offline.",
    heroBody:
      "DermXplain helps frontline healthcare workers classify common skin concerns, understand what influenced the result, and choose a clear next step.",
    start: "Start an assessment",
    browse: "Browse condition guide",
  },
  ceb: {
    nav: ["Panguna", "Bag-ong pagsusi", "Kasaysayan", "Giya sa kondisyon"],
    short: ["Panguna", "Susi", "Kasaysayan", "Giya"],
    offline: "Andam bisan offline",
    heroTag: "Masabtan, pribado, ug gihimo alang sa RHU",
    heroTitle: "Masaligon nga skin triage,",
    heroAccent: "bisan walay internet.",
    heroBody:
      "Ang DermXplain motabang sa mga health worker sa pag-ila sa kasagarang problema sa panit, pagsabot sa resulta, ug pagpili sa hustong sunod nga lakang.",
    start: "Sugdi ang pagsusi",
    browse: "Tan-awa ang giya",
  },
  fil: {
    nav: ["Tahanan", "Bagong pagsusuri", "Kasaysayan", "Gabay sa kondisyon"],
    short: ["Tahanan", "Suriin", "Kasaysayan", "Gabay"],
    offline: "Handa kahit offline",
    heroTag: "Nauunawaan, pribado, at ginawa para sa RHU",
    heroTitle: "Mas tiyak na skin triage,",
    heroAccent: "kahit walang internet.",
    heroBody:
      "Tinutulungan ng DermXplain ang mga frontline health worker na suriin ang karaniwang kondisyon sa balat, unawain ang resulta, at pumili ng malinaw na susunod na hakbang.",
    start: "Magsimula ng pagsusuri",
    browse: "Tingnan ang gabay",
  },
} as const;

const conditions = [
  {
    name: "Scabies",
    image: "scabies.jpg",
    credit: "Photo: Dineshkumar Nallaveerappan · CC BY-SA 4.0 · Wikimedia Commons",
    type: "Infectious",
    color: "mint",
    summary: "A contagious infestation that often causes intense itching and a pimple-like rash.",
    signs: [
      "Intense itching, often worse at night",
      "Small bumps or thin burrow lines",
      "Common between fingers and at the wrists",
    ],
  },
  {
    name: "Tinea",
    image: "tinea.jpg",
    credit: "Photo: Grook Da Oger · CC BY-SA 3.0 · Wikimedia Commons",
    subtitle: "Dermatophytosis",
    type: "Infectious",
    color: "blue",
    summary: "A common superficial fungal infection, often called ringworm.",
    signs: [
      "Ring-shaped or scaly border",
      "Itchy, slowly expanding patch",
      "May have clearer skin in the center",
    ],
  },
  {
    name: "Atopic dermatitis",
    image: "atopic-dermatitis.jpg",
    credit: "Photo: Jambula · Public domain · Wikimedia Commons",
    subtitle: "Eczema",
    type: "Inflammatory",
    color: "lilac",
    summary: "A chronic inflammatory condition that causes dry, itchy, irritated skin.",
    signs: ["Dry or scaly patches", "Persistent itching", "May thicken after repeated scratching"],
  },
  {
    name: "Psoriasis",
    image: "psoriasis.jpg",
    credit: "Photo: TealComet · CC0 · Wikimedia Commons",
    type: "Inflammatory",
    color: "rose",
    summary: "A chronic immune-mediated condition that produces well-defined scaly plaques.",
    signs: [
      "Thick, clearly defined patches",
      "Silvery or pale scale",
      "Often affects elbows, knees, or scalp",
    ],
  },
  {
    name: "Melanocytic nevus",
    image: "nevus.jpg",
    credit: "Photo: Myanmar Wik · CC BY-SA 4.0 · Wikimedia Commons",
    subtitle: "Common mole",
    type: "Benign lesion",
    color: "sand",
    summary: "A usually harmless growth made up of pigment-producing skin cells.",
    signs: ["Even color and regular border", "Often round or oval", "Monitor for ABCDE changes"],
  },
  {
    name: "Suspicious lesion",
    image: "suspicious-lesion.jpg",
    credit: "Photo: Xavier-Júnior et al. (acral melanoma) · CC BY 4.0 · Wikimedia Commons",
    type: "Needs specialist review",
    color: "amber",
    summary: "A lesion with visual features that may need urgent specialist evaluation.",
    signs: [
      "Asymmetry or irregular border",
      "Multiple colors or rapid change",
      "Bleeding or non-healing area",
    ],
  },
];

// Case history comes from this device only (results, never photos).
function caseDate(iso: string) {
  const d = new Date(iso);
  const now = new Date();
  const time = d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  const days = Math.floor((new Date(now.toDateString()).getTime() - new Date(d.toDateString()).getTime()) / 864e5);
  if (days === 0) return `${t("Today")}, ${time}`;
  if (days === 1) return `${t("Yesterday")}, ${time}`;
  return `${d.toLocaleDateString([], { day: "numeric", month: "short", year: d.getFullYear() === now.getFullYear() ? undefined : "numeric" })}, ${time}`;
}

function caseView(c: CaseRecord) {
  const info = TIER_INFO[c.tier];
  return {
    id: c.id,
    condition: className(c.top1),
    date: caseDate(c.createdAt),
    confidence: Math.round(c.confidence * 100),
    tier: info.title,
    tone: info.tone,
    location: c.location || "Site not recorded",
    record: c,
  };
}

/** DermXplain mark: a shield (trust) holding a skin lesion under a warm heat ring (explainability),
 *  framed by scan brackets (classification). Drawn at 24 px units so it stays sharp at any size. */
function BrandMark({ size = 40 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 48 48" aria-hidden="true" className="brand-mark-svg">
      <defs>
        <linearGradient id="dx-shield" x1="8" y1="4" x2="40" y2="44" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="#0d3b66" />
          <stop offset="1" stopColor="#1f7a70" />
        </linearGradient>
        <radialGradient id="dx-heat" cx="24" cy="23" r="10" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="#ffd25a" />
          <stop offset="0.55" stopColor="#f07a3a" stopOpacity="0.9" />
          <stop offset="1" stopColor="#f07a3a" stopOpacity="0" />
        </radialGradient>
      </defs>
      <path d="M24 3 41 9v12.5C41 32.7 33.9 41.3 24 45 14.1 41.3 7 32.7 7 21.5V9z" fill="url(#dx-shield)" />
      <path d="M12 33c4-2.6 8-2.6 12 0s8 2.6 12 0" fill="none" stroke="#9fe3d6" strokeWidth="1.8" strokeLinecap="round" opacity="0.9" />
      <circle cx="24" cy="22" r="10" fill="url(#dx-heat)" />
      <circle cx="24" cy="22" r="4.2" fill="#fff" />
      <circle cx="24" cy="22" r="2.1" fill="#0d3b66" />
      <path d="M15 15v-3h3M30 12h3v3M33 29v3h-3M18 32h-3v-3" fill="none" stroke="#fff" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function Brand() {
  return (
    <div className="brand">
      <BrandMark />
      <span className="brand-text">
        <strong>{t("DermXplain")}</strong>
        <small>{t("Explainable clinical support")}</small>
      </span>
    </div>
  );
}

/** Guide photo with a quiet fallback: if the file is missing, the coloured panel shows instead. */
function GuidePhoto({ src, alt }: { src?: string; alt: string }) {
  const [failed, setFailed] = useState(false);
  if (!src || failed) return null;
  return (
    <img
      className="guide-photo"
      src={`${import.meta.env.BASE_URL}guide/${src}`}
      alt={alt}
      loading="lazy"
      onError={() => setFailed(true)}
    />
  );
}

const LANGUAGES: { id: Language; label: string; native: string; code: string }[] = [
  { id: "en", label: "English", native: "English", code: "EN" },
  { id: "ceb", label: "Cebuano", native: "Binisaya", code: "CEB" },
  { id: "fil", label: "Filipino", native: "Tagalog", code: "FIL" },
];

/** Language picker: a button showing the current language, opening a labelled list. */
function LanguageMenu({ language, onLanguage }: { language: Language; onLanguage: (l: Language) => void }) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  const current = LANGUAGES.find((l) => l.id === language) ?? LANGUAGES[0];
  useEffect(() => {
    if (!open) return;
    const close = (event: MouseEvent | KeyboardEvent) => {
      if (event instanceof KeyboardEvent ? event.key === "Escape" : !ref.current?.contains(event.target as Node))
        setOpen(false);
    };
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", close);
    return () => {
      document.removeEventListener("mousedown", close);
      document.removeEventListener("keydown", close);
    };
  }, [open]);
  return (
    <div className="lang-menu" ref={ref}>
      <button
        className="lang-trigger"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label={`Language: ${current.label}. Change language`}
        onClick={() => setOpen(!open)}
      >
        <Icon name="language" size={18} />
        <span className="lang-full">{tr(current.label)}</span>
        <span className="lang-code">{tr(current.code)}</span>
        <Icon name="chevron" size={15} />
      </button>
      {open && (
        <ul className="lang-list" role="listbox" aria-label={t("Choose language")}>
          {LANGUAGES.map((l) => (
            <li key={l.id}>
              <button
                role="option"
                aria-selected={l.id === language}
                className={l.id === language ? "selected" : ""}
                onClick={() => {
                  onLanguage(l.id);
                  setOpen(false);
                }}
              >
                <span>
                  <strong>{tr(l.label)}</strong>
                  {l.native !== l.label && <small>{tr(l.native)}</small>}
                </span>
                {l.id === language && <Icon name="check" size={17} />}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function Header({
  page,
  language,
  onPage,
  onLanguage,
  onAccessibility,
  onHelp,
  onProfile,
}: {
  page: Page;
  language: Language;
  onPage: (page: Page) => void;
  onLanguage: (language: Language) => void;
  onAccessibility: () => void;
  onHelp: () => void;
  onProfile: () => void;
}) {
  const copy = localized[language];
  return (
    <header className="site-header">
      <div className="header-inner">
        <button
          className="brand-button"
          onClick={() => onPage("home")}
          aria-label={t("DermXplain home")}
        >
          <Brand />
        </button>
        <nav className="desktop-nav" aria-label={t("Primary navigation")}>
          {nav.map((item, index) => (
            <button
              key={item.id}
              className={page === item.id ? "active" : ""}
              onClick={() => onPage(item.id)}
              aria-current={page === item.id ? "page" : undefined}
              aria-label={copy.nav[index]}
            >
              <Icon name={item.icon} size={18} />
              {tr(copy.short[index])}
            </button>
          ))}
        </nav>
        <div className="header-actions">
          <span className="offline-status" title={copy.offline}>
            <i></i>
            <Icon name="wifi" size={16} /> <b>{tr(copy.offline)}</b>
          </span>
          <LanguageMenu language={language} onLanguage={onLanguage} />
          <button
            className="round-button accessibility-button"
            onClick={onAccessibility}
            aria-label={t("Accessibility settings")}
          >
            <Icon name="accessibility" />
          </button>
          <button
            className="round-button help-button"
            onClick={onHelp}
            aria-label={t("Help and support")}
          >
            <Icon name="help" />
          </button>
          <button className="profile-button" aria-label={t("Open profile")} onClick={onProfile}>
            <span>{t("AM")}</span>
            <b>{t("Alex")}</b>
            <Icon name="chevron" size={15} />
          </button>
        </div>
      </div>
    </header>
  );
}

function PageIntro({
  eyebrow,
  title,
  description,
  action,
}: {
  eyebrow: string;
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <div className="page-intro">
      <div>
        <span className="eyebrow">{tr(eyebrow)}</span>
        <h1>{tr(title)}</h1>
        <p>{tr(description)}</p>
      </div>
      {tr(action)}
    </div>
  );
}

function HomePage({
  language,
  onPage,
}: {
  language: Language;
  onPage: (page: Page) => void;
}) {
  const copy = localized[language];
  const recent = loadCases().slice(0, 3).map(caseView);
  return (
    <main id="main-content" className="page">
      <section className="hero">
        <div className="hero-copy">
          <span className="eyebrow light">
            <Icon name="spark" size={16} /> {tr(copy.heroTag)}
          </span>
          <h1>
            {tr(copy.heroTitle)}
            <br />
            <em>{tr(copy.heroAccent)}</em>
          </h1>
          <p>{tr(copy.heroBody)}</p>
          <div className="hero-actions">
            <button className="button primary" onClick={() => onPage("assessment")}>
              <Icon name="camera" /> {tr(copy.start)} <Icon name="arrow" size={18} />
            </button>
            <button className="button ghost" onClick={() => onPage("guide")}>
              <Icon name="book" /> {tr(copy.browse)}
            </button>
          </div>
          <div className="hero-trust">
            <span>
              <Icon name="lock" size={17} />{" "}{t("Images stay on this device")}
</span>
            <span>
              <Icon name="shield" size={17} />{" "}{t("Decision support, not diagnosis")}
</span>
          </div>
        </div>
        <div className="hero-demo">
          <div className="demo-top">
            <span>
              <i></i>{" "}{t("On-device analysis")}
</span>
            <b>{t("DX–0249")}</b>
          </div>
          <div className="demo-image">
            <img src={DEMO_IMAGE} alt={t("Demonstration skin assessment")} />
            <span className="focus-ring"></span>
            <span className="image-label">
              <Icon name="eye" size={16} />{" "}{t("Area of influence")}
</span>
          </div>
          <div className="demo-result">
            <div>
              <small>{t("Most likely classification")}</small>
              <strong>{t("Tinea")}</strong>
              <span>{t("Dermatophytosis")}</span>
            </div>
            <b>
              82%<small>{t("confidence")}</small>
            </b>
          </div>
          <div className="demo-action">
            <span>
              <Icon name="clock" size={18} />
            </span>
            <div>
              <small>{t("Recommended next step")}</small>
              <strong>{t("Prompt RHU consultation")}</strong>
            </div>
            <Icon name="arrow" size={18} />
          </div>
        </div>
      </section>

      <section className="stat-strip" aria-label={t("System qualities")}>
        <div>
          <span>
            <Icon name="wifi" />
          </span>
          <strong>{t("Works offline")}</strong>
          <small>{t("After one-time installation")}</small>
        </div>
        <div>
          <span>
            <Icon name="eye" />
          </span>
          <strong>{t("Explains every result")}</strong>
          <small>{t("With a visual influence map")}</small>
        </div>
        <div>
          <span>
            <Icon name="lock" />
          </span>
          <strong>{t("Private by design")}</strong>
          <small>{t("No external image storage")}</small>
        </div>
        <div>
          <span>
            <Icon name="book" />
          </span>
          <strong>{t("Clear triage guidance")}</strong>
          <small>{t("Aligned to RHU workflows")}</small>
        </div>
      </section>

      <section className="home-grid">
        <div className="section-card recent-section">
          <div className="section-title">
            <div>
              <span className="eyebrow">{t("Saved on this device")}</span>
              <h2>{t("Recent assessments")}</h2>
            </div>
            <button className="text-link" onClick={() => onPage("history")}>
{t("View all")}{" "}<Icon name="arrow" size={17} />
            </button>
          </div>
          <div className="recent-list">
            {recent.length === 0 && (
              <div className="empty-state compact">
                <Icon name="scan" size={26} />
                <h3>{t("No saved assessments yet")}</h3>
                <p>{t("Results you save appear here. Photos are never stored.")}</p>
              </div>
            )}
            {recent.map((item, index) => (
              <button className="recent-case" key={item.id} onClick={() => onPage("history")}>
                <span className={"case-art art-" + (index % 3)}>
                  <Icon name="scan" />
                </span>
                <span className="recent-info">
                  <small>
                    {tr(item.id)} · {tr(item.date)}
                  </small>
                  <strong>{tr(item.condition)}</strong>
                  <span>{tr(item.confidence)}{t("% confidence")}</span>
                </span>
                <span className={"tier " + item.tone}>{tr(item.tier)}</span>
                <Icon name="arrow" size={18} />
              </button>
            ))}
          </div>
        </div>
        <aside className="section-card getting-started">
          <span className="eyebrow">{t("Simple by design")}</span>
          <h2>{t("From image to action")}</h2>
          <div className="workflow-list">
            <div>
              <b>01</b>
              <span>
                <strong>{t("Capture clearly")}</strong>
                <small>{t("Use even light and include healthy skin around the concern.")}</small>
              </span>
            </div>
            <div>
              <b>02</b>
              <span>
                <strong>{t("Review the explanation")}</strong>
                <small>{t("See where the model focused and how confident it is.")}</small>
              </span>
            </div>
            <div>
              <b>03</b>
              <span>
                <strong>{t("Use clinical judgment")}</strong>
                <small>{t("Consider the full patient context before acting.")}</small>
              </span>
            </div>
          </div>
          <button className="button soft" onClick={() => onPage("guide")}>
{t("Learn how DermXplain works")}{" "}<Icon name="arrow" size={17} />
          </button>
        </aside>
      </section>
      <SafetyNote />
    </main>
  );
}

function AssessmentPage({
  initialStage = "safety",
  initialUncertain = false,
  onDone,
}: {
  initialStage?: AssessmentStage;
  initialUncertain?: boolean;
  onDone: () => void;
}) {
  const [stage, setStage] = useState<AssessmentStage>(initialStage);
  const [selected, setSelected] = useState(initialStage === "review" || initialStage === "result");
  const [quality, setQuality] = useState<"idle" | "checking" | "passed" | "failed">(
    initialStage === "review" || initialStage === "result" ? "passed" : "idle",
  );
  const [qualityReport, setQualityReport] = useState<QualityReport | null>(null);
  const [imageSrc, setImageSrc] = useState(DEMO_IMAGE);
  const [redFlags, setRedFlags] = useState<string[]>([]);
  const [safetyAcknowledged, setSafetyAcknowledged] = useState(false);
  const [location, setLocation] = useState("Arm");
  const [duration, setDuration] = useState("1–4 weeks");
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [caseId] = useState(nextCaseId);
  const stages: AssessmentStage[] = ["safety", "capture", "review", "result"];
  useEffect(() => {
    localStorage.setItem("dermxplain-draft-stage", stage);
  }, [stage]);
  useEffect(() => {
    ensureModel().catch(() => undefined); // warm up the runtime while the user reads the safety step
  }, []);
  const useImage = async (src: string) => {
    setImageSrc(src);
    setSelected(true);
    setAnalysis(null);
    setQuality("checking");
    try {
      const report = await checkQuality(src);
      setQualityReport(report);
      setQuality(report.ok ? "passed" : "failed");
    } catch {
      setQualityReport(null);
      setQuality("failed");
    }
  };
  const selectImage = () => useImage(DEMO_IMAGE);
  const chooseFile = (file?: File) => {
    if (!file) return;
    useImage(URL.createObjectURL(file));
  };
  const runAnalysis = async () => {
    setAnalyzing(true);
    setAnalysisError(null);
    try {
      const result = await analyze(imageSrc);
      setAnalysis(result);
      setStage("result");
    } catch (error) {
      setAnalysisError(error instanceof Error ? error.message : "Analysis failed");
    } finally {
      setAnalyzing(false);
    }
  };
  return (
    <main id="main-content" className="page">
      <PageIntro
        eyebrow={t("New assessment")}
        title={stage === "result" ? t("Assessment result") : t("Assess a skin concern")}
        description={
          stage === "result"
            ? t("Review the classification, explanation, and recommended next step.")
            : t("A guided four-step process designed for safe, consistent use at the point of care.")
        }
        action={
          <span className="privacy-chip">
            <Icon name="lock" size={17} />{" "}{t("Private on-device analysis")}
</span>
        }
      />
      <div className="stepper" aria-label={t("Assessment progress")}>
        {stages.map((item, index) => (
          <div key={item} className={stages.indexOf(stage) >= index ? "complete" : ""}>
            <span>
              {stages.indexOf(stage) > index ? <Icon name="check" size={17} /> : index + 1}
            </span>
            <b>
              {item === "safety"
                ? t("Safety")
                : item === "capture"
                  ? t("Image")
                  : item === "review"
                    ? t("Clinical context")
                    : t("Result")}
            </b>
          </div>
        ))}
      </div>

      {stage === "safety" && (
        <section className="assessment-card">
          <div className="assessment-heading">
            <span className="number-badge">01</span>
            <div>
              <h2>{t("Check for urgent warning signs first")}</h2>
              <p>{t("Do not delay emergency care while waiting for an image assessment.")}</p>
            </div>
          </div>
          <div className="safety-gate">
            <div className="safety-gate-intro">
              <span className="safety-gate-icon">
                <Icon name="shield" size={30} />
              </span>
              <div>
                <h3>{t("Is the patient experiencing any of these?")}</h3>
                <p>{t("Select every sign that is currently present.")}</p>
              </div>
            </div>
            <div className="red-flag-grid">
              {[
                "Difficulty breathing",
                "Facial or throat swelling",
                "High fever or acutely unwell",
                "Severe pain or rapidly spreading rash",
                "Extensive blistering",
                "Eye or mouth involvement",
              ].map((flag) => (
                <label className="red-flag-option" key={flag}>
                  <input
                    type="checkbox"
                    checked={redFlags.includes(flag)}
                    onChange={() =>
                      setRedFlags((current) =>
                        current.includes(flag)
                          ? current.filter((item) => item !== flag)
                          : [...current, flag],
                      )
                    }
                  />
                  <span>
                    <Icon name="check" size={15} />
                  </span>
                  {tr(flag)}
                </label>
              ))}
            </div>
            {redFlags.length > 0 ? (
              <div className="emergency-alert" role="alert">
                <Icon name="alert" size={25} />
                <div>
                  <strong>{t("Do not wait for image analysis")}</strong>
                  <p>
{t("Follow your RHU emergency protocol or arrange immediate medical evaluation. DermXplain must not delay urgent care.")}
</p>
                  <label>
                    <input
                      type="checkbox"
                      checked={safetyAcknowledged}
                      onChange={(event) => setSafetyAcknowledged(event.target.checked)}
                    />{" "}
{t("Emergency guidance has been acknowledged")}
</label>
                </div>
              </div>
            ) : (
              <div className="no-red-flags">
                <Icon name="check" />
                <p>
                  <strong>{t("No urgent warning signs selected")}</strong>
                  <span>
{t("Continue with the image assessment. Use clinical judgment if the patient’s condition changes.")}
</span>
                </p>
              </div>
            )}
          </div>
          <div className="card-actions">
            <button className="button ghost" onClick={onDone}>
{t("Cancel")}
</button>
            <button
              className="button primary"
              disabled={redFlags.length > 0 && !safetyAcknowledged}
              onClick={() => setStage("capture")}
            >
              {redFlags.length > 0 ? t("Continue for documentation") : t("Continue to image")}{" "}
              <Icon name="arrow" size={18} />
            </button>
          </div>
        </section>
      )}

      {stage === "capture" && (
        <section className="assessment-card">
          <div className="assessment-heading">
            <span className="number-badge">02</span>
            <div>
              <h2>{t("Add a clear image")}</h2>
              <p>
{t("Capture the affected area in bright, even light. The image never leaves this device.")}
</p>
            </div>
          </div>
          <div className="capture-grid">
            <div className={"upload-area " + (selected ? "has-image" : "")}>
              {selected ? (
                <>
                  <img src={imageSrc} alt={t("Selected demonstration image of skin concern")} />
                  <span className="ready-label">
                    <Icon name="check" size={17} />{" "}{t("Image ready")}
</span>
                  <button
                    className="replace-button"
                    onClick={() => {
                      setSelected(false);
                      setQuality("idle");
                    }}
                  >
{t("Replace image")}
</button>
                </>
              ) : (
                <>
                  <span className="camera-icon">
                    <Icon name="camera" size={35} />
                  </span>
                  <h3>{t("Add a skin image")}</h3>
                  <p>{t("Take or choose a photo, or try the demonstration image.")}</p>
                  <div>
                    <button className="button primary" onClick={selectImage}>
                      <Icon name="camera" />{" "}{t("Use demo image")}
</button>
                    <label className="button outline file-button">
                      <Icon name="upload" />{" "}{t("Choose from device")}
<input
                        type="file"
                        accept="image/png,image/jpeg"
                        onChange={(event) => chooseFile(event.target.files?.[0])}
                      />
                    </label>
                    <label className="button outline file-button">
                      <Icon name="camera" />{" "}{t("Take photo")}
<input
                        type="file"
                        accept="image/*"
                        capture="environment"
                        onChange={(event) => chooseFile(event.target.files?.[0])}
                      />
                    </label>
                  </div>
                  <small>{t("JPG or PNG · Stored only on this device")}</small>
                </>
              )}
            </div>
            <aside className="capture-tips">
              <span className="eyebrow">{t("Photo checklist")}</span>
              <h3>{t("Help the model see clearly")}</h3>
              {[
                "Use bright, even lighting",
                "Keep the affected area in focus",
                "Include some unaffected skin",
                "Avoid filters, glare, and shadows",
              ].map((tip, index) => (
                <div key={tip}>
                  <span>{index + 1}</span>
                  <p>{tr(tip)}</p>
                </div>
              ))}
              <div className="secure-note">
                <Icon name="shield" />
                <p>
                  <strong>{t("Designed for privacy")}</strong>
                  <small>{t("Images are processed locally and never sent to a server.")}</small>
                </p>
              </div>
              {quality === "checking" && (
                <div className="quality-report">
                  <Icon name="clock" />
                  <p>
                    <strong>{t("Checking image quality…")}</strong>
                    <small>{t("Looking at focus and lighting on this device.")}</small>
                  </p>
                </div>
              )}
              {quality === "passed" && (
                <div className="quality-report">
                  <Icon name="check" />
                  <p>
                    <strong>{t("Image quality passed")}</strong>
                    <small>{t("Focus and lighting are suitable for analysis.")}</small>
                  </p>
                </div>
              )}
              {quality === "failed" && (
                <div className="quality-report quality-warning" role="status">
                  <Icon name="alert" />
                  <p>
                    <strong>{t("Consider retaking the photo")}</strong>
                    <small>
                      {qualityReport
                        ? qualityReport.problems
                            .map((p) =>
                              t(
                                {
                                  too_dark: "The image is too dark.",
                                  too_bright: "The image is overexposed.",
                                  blurry: "The image looks blurry.",
                                  too_small: "The image resolution is too low.",
                                  not_skin: "The photo may not show skin. Centre the affected skin and fill the frame.",
                                }[p],
                              ),
                            )
                            .join(" ")
                        : t("The image could not be checked.")}{" "}
{t("You can continue, but results may be less reliable.")}
</small>
                  </p>
                </div>
              )}
            </aside>
          </div>
          <div className="card-actions">
            <button className="button ghost" onClick={onDone}>
{t("Cancel")}
</button>
            <button
              className="button primary"
              disabled={!selected || quality === "checking" || quality === "idle"}
              onClick={() => setStage("review")}
            >
{t("Continue to clinical context")}{" "}<Icon name="arrow" size={18} />
            </button>
          </div>
        </section>
      )}

      {stage === "review" && (
        <section className="assessment-card">
          <div className="assessment-heading">
            <span className="number-badge">03</span>
            <div>
              <h2>{t("Add clinical context")}</h2>
              <p>
{t("These details support safer triage. They do not change the image classification.")}
</p>
            </div>
          </div>
          <div className="review-grid">
            <div className="review-photo">
              <img src={imageSrc} alt={t("Skin image being reviewed")} />
              <button onClick={() => setStage("capture")}>
                <Icon name="camera" size={17} />{" "}{t("Change image")}
</button>
            </div>
            <form
              className="context-form"
              onSubmit={(event) => {
                event.preventDefault();
                runAnalysis();
              }}
            >
              <label>
{t("Where is the concern located?")}
<select value={location} onChange={(event) => setLocation(event.target.value)}>
                  <option>{t("Arm")}</option>
                  <option>{t("Leg")}</option>
                  <option>{t("Torso")}</option>
                  <option>{t("Head or neck")}</option>
                  <option>{t("Other")}</option>
                </select>
              </label>
              <label>
{t("How long has it been present?")}
<select value={duration} onChange={(event) => setDuration(event.target.value)}>
                  <option>{t("Less than 1 week")}</option>
                  <option>{t("1–4 weeks")}</option>
                  <option>{t("More than 1 month")}</option>
                  <option>{t("Not sure")}</option>
                </select>
              </label>
              <fieldset>
                <legend>{t("Are any warning signs present?")}</legend>
                {[
                  "Severe pain or intense itching",
                  "Rapid change or spreading",
                  "Fever or feeling unwell",
                ].map((text) => (
                  <label className="check-option" key={text}>
                    <input type="checkbox" />
                    <span>
                      <Icon name="check" size={14} />
                    </span>
                    {tr(text)}
                  </label>
                ))}
              </fieldset>
              <div className="context-callout">
                <Icon name="info" />
                <p>
                  <strong>{t("Why this matters")}</strong>
                  <small>
{t("Symptoms and timing help determine the appropriate urgency and referral pathway.")}
</small>
                </p>
              </div>
              <div className="card-actions inline">
                <button type="button" className="button ghost" onClick={() => setStage("capture")}>
{t("Back")}
</button>
                <button className="button primary" disabled={analyzing}>
                  <Icon name="spark" /> {analyzing ? t("Analyzing on this device…") : t("Analyze on this device")}
                </button>
              </div>
              {analysisError && (
                <div className="quality-report quality-warning" role="alert">
                  <Icon name="alert" />
                  <p>
                    <strong>{t("The analysis could not run")}</strong>
                    <small>{tr(analysisError)}{t(". Check that the app finished installing, then try again.")}</small>
                  </p>
                </div>
              )}
            </form>
          </div>
        </section>
      )}
      {stage !== "result" && stage !== "safety" && (
        <div className="draft-indicator">
          <Icon name="check" size={15} />{" "}{t("Draft saved privately on this device")}
</div>
      )}
      {stage === "result" && (
        <ResultView
          imageSrc={imageSrc}
          uncertain={analysis ? analysis.uncertain : initialUncertain}
          analysis={analysis}
          caseId={caseId}
          onSave={analysis ? () => saveCase(caseId, analysis, location, duration) : undefined}
          onRetake={() => {
            setSelected(false);
            setQuality("idle");
            setStage("capture");
          }}
          onFinish={onDone}
        />
      )}
    </main>
  );
}

/** Draws the model's input crop with the Grad-CAM++ map on top (bilinear-upsampled from 7x7). */
function HeatmapCanvas({ analysis, show }: { analysis: Analysis; show: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const img = new Image();
    img.onload = () => {
      const ctx = canvas.getContext("2d")!;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      // an all-zero map (no positive evidence) would tint the whole photo blue, so skip it
      if (show && analysis.cam.some((v) => v > 0)) drawOverlay(canvas, analysis.cam, analysis.camH, analysis.camW, 0.45);
    };
    img.src = analysis.cropUrl;
  }, [analysis, show]);
  return (
    <canvas
      ref={ref}
      width={448}
      height={448}
      className="heatmap-canvas"
      role="img"
      aria-label={show ? t("Skin image with Grad-CAM++ heatmap overlay") : t("Skin image analysed by the model")}
    />
  );
}

function pct(p: number) {
  return `${Math.round(p * 100)}%`;
}

function ResultView({
  imageSrc = DEMO_IMAGE,
  uncertain = false,
  analysis = null,
  caseId = "DX–0249",
  onSave,
  onRetake,
  onFinish,
}: {
  imageSrc?: string;
  uncertain?: boolean;
  analysis?: Analysis | null;
  caseId?: string;
  onSave?: () => void;
  onRetake?: () => void;
  onFinish: () => void;
}) {
  const [heatmap, setHeatmap] = useState(true);
  const [modelInfo, setModelInfo] = useState(false);
  // With a live analysis, everything below comes from the model; without one (history demo
  // entries), the original prototype content is shown.
  const top = analysis?.top3[0];
  const tier = analysis ? TIER_INFO[analysis.tier] : null;
  const when = analysis
    ? analysis.createdAt.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })
    : "Today, 9:41 AM";
  const finish = () => {
    onSave?.();
    onFinish();
  };
  if (uncertain) {
    return (
      <div className="uncertain-layout">
        <section className="uncertain-card">
          <span className="uncertain-icon">
            <Icon name="help" size={34} />
          </span>
          <span className="eyebrow amber">{t("Low-confidence result")}</span>
          <h2>{t("Unable to classify confidently")}</h2>
          <p>
{t("The model could not reliably distinguish between the leading possibilities. This is a safe system response—not a failed assessment.")}
</p>
          <div className="uncertain-score">
            <div>
              <small>{t("Leading possibilities")}</small>
              {analysis ? (
                analysis.top3.slice(0, 2).map((item) => (
                  <strong key={item.cls}>
                    {tr(CLASS_INFO[item.cls].name)} <span>{pct(item.p)}</span>
                  </strong>
                ))
              ) : (
                <>
                  <strong>
{t("Tinea")}{" "}<span>46%</span>
                  </strong>
                  <strong>
{t("Atopic dermatitis")}{" "}<span>41%</span>
                  </strong>
                </>
              )}
            </div>
            <div className="close-result">
              <Icon name="info" />
              <p>
                {analysis && analysis.top3[0].p < 0.5
                  ? t("The top result is below 50% confidence, so DermXplain will not recommend a classification.")
                  : t("The top two results are within 10%, so DermXplain will not recommend a classification.")}
              </p>
            </div>
          </div>
          <h3>{t("What to do next")}</h3>
          <div className="uncertain-actions">
            <div>
              <span>1</span>
              <p>
                <strong>{t("Check the image")}</strong>
                <small>{t("Retake it if there is blur, glare, or poor framing.")}</small>
              </p>
            </div>
            <div>
              <span>2</span>
              <p>
                <strong>{t("Use clinical findings")}</strong>
                <small>{t("Review symptoms, history, and the full skin examination.")}</small>
              </p>
            </div>
            <div>
              <span>3</span>
              <p>
                <strong>{t("Request specialist review")}</strong>
                <small>{t("Use an NTSP teleconsult or the next available referral pathway.")}</small>
              </p>
            </div>
          </div>
          <div className="card-actions inline">
            <button className="button outline" onClick={finish}>
{t("Save and return home")}
</button>
            <button className="button primary" onClick={onRetake ?? onFinish}>
              <Icon name="camera" />{" "}{t("Retake image")}
</button>
          </div>
        </section>
        <aside className="uncertain-referral">
          <span className="triage-symbol">
            <Icon name="clock" size={27} />
          </span>
          <span className="eyebrow amber">{t("Recommended action")}</span>
          <h2>{t("Urgent referral")}</h2>
          <p>
{t("Arrange dermatology review at the next available appointment. A specialist should review uncertain cases.")}
</p>
          <div className="time-box">
            <small>{t("Suggested timeframe")}</small>
            <strong>{t("As soon as practically available")}</strong>
          </div>
          <div className="urgent-note">
            <Icon name="alert" />
            <p>
              <strong>{t("Escalate immediately if")}</strong>
              <small>
{t("There is rapid change, severe pain, fever, facial swelling, breathing difficulty, or the patient appears acutely unwell.")}
</small>
            </p>
          </div>
        </aside>
        <SafetyNote />
      </div>
    );
  }
  return (
    <div className="result-layout">
      <div className="result-main">
        <section className="result-card classification-card">
          <div className="result-card-head">
            <span className="success-pill">
              <Icon name="check" size={16} />{" "}{t("Analysis complete")}
</span>
            <span>
{t("Case")}{" "}{tr(caseId)} · {tr(when)}
            </span>
          </div>
          <div className="classification">
            <div>
              <small>{t("Most likely classification")}</small>
              {top ? (
                <>
                  <h2>
                    {tr(CLASS_INFO[top.cls].name)}{" "}
                    {CLASS_INFO[top.cls].subtitle && <span>({tr(CLASS_INFO[top.cls].subtitle)})</span>}
                  </h2>
                  <p>{t("The image shares visual patterns commonly associated with")}{" "}{tr(CLASS_INFO[top.cls].pattern)}.</p>
                </>
              ) : (
                <>
                  <h2>
{t("Tinea")}{" "}<span>{t("(dermatophytosis)")}</span>
                  </h2>
                  <p>
{t("The image shares visual patterns commonly associated with a superficial fungal skin infection.")}
</p>
                </>
              )}
            </div>
            <div className="score">
              <strong>{top ? pct(top.p) : "82%"}</strong>
              <span>{t("confidence")}</span>
            </div>
          </div>
          <div className="score-track">
            <i style={{ width: top ? pct(top.p) : "82%" }}></i>
          </div>
          <div className="track-labels">
            <span>{t("Lower confidence")}</span>
            <span>{t("Higher confidence")}</span>
          </div>
          {analysis && (
            <ol className="top3-list" aria-label={t("Top three possibilities")}>
              {analysis.top3.map((item, rank) => (
                <li key={item.cls}>
                  <b>{rank + 1}</b>
                  <span>{tr(className(item.cls))}</span>
                  <i>
                    <em style={{ width: pct(item.p) }}></em>
                  </i>
                  <strong>{pct(item.p)}</strong>
                </li>
              ))}
            </ol>
          )}
          {analysis?.modelVersion.includes("untrained") && (
            <div className="caution-callout" role="note">
              <Icon name="alert" />
              <p>
                <strong>{t("Test model.")}</strong>{" "}{t("This build uses an untrained placeholder model, so these numbers are meaningless. The trained model replaces it after training finishes.")}
</p>
            </div>
          )}
        </section>
        <section className="result-card">
          <div className="section-title">
            <div>
              <span className="eyebrow">{t("Explainable AI")}</span>
              <h2>{t("Why the model suggested this")}</h2>
              <p>{t("Warmer colors show the areas that most influenced the classification.")}</p>
            </div>
            <button
              className={"switch-button " + (heatmap ? "on" : "")}
              onClick={() => setHeatmap(!heatmap)}
              aria-pressed={heatmap}
            >
              <i>
                <b></b>
              </i>
              {heatmap ? t("Heatmap on") : t("Heatmap off")}
            </button>
          </div>
          <div className="explanation-grid">
            <div className="explanation-image">
              {analysis ? (
                <HeatmapCanvas analysis={analysis} show={heatmap} />
              ) : (
                <>
                  <img src={imageSrc} alt={t("Assessed skin concern")} />
                  {heatmap && <span className="heatmap"></span>}
                </>
              )}
              <small>
{t("Grad-CAM++ visual explanation")}
{analysis ? ` · ${Math.round(analysis.inferenceMs)} ms ${t("on this device")}` : ""}
              </small>
            </div>
            <div className="explanation-copy">
              <div className="influence-legend">
                <i></i>
                <span>{t("Lower influence")}</span>
                <b></b>
                <span>{t("Higher influence")}</span>
              </div>
              <h3>{t("What the model focused on")}</h3>
              {top ? (
                <p>
{t("Warmer areas raised the")}{" "}{getLang() === "en" ? CLASS_INFO[top.cls].name.toLowerCase() : tr(CLASS_INFO[top.cls].name)}{" "}{t("score the most. The map is computed on this device from the model's last convolutional layer.")}
</p>
              ) : (
                <p>
{t("The highlighted area follows the ring-shaped border of the visible skin change—a pattern often associated with tinea.")}
</p>
              )}
              <div className="positive-callout">
                <Icon name="check" />
                <p>
                  <strong>{top ? t("Check where the model looked") : t("Focus overlaps the concern")}</strong>
                  <small>
                    {top
                      ? t("Trust the result more if the warm area sits on the skin change, and less if it sits on background, hair, or a ruler.")
                      : t("The model focused on the visible skin change rather than the background.")}
                  </small>
                </p>
              </div>
              <div className="caution-callout">
                <Icon name="info" />
                <p>
{t("A heatmap explains")}{" "}<strong>{t("where")}</strong>{" "}{t("the model looked. It does not prove the classification is correct.")}
</p>
              </div>
            </div>
          </div>
        </section>
      </div>
      <aside className={"triage-panel" + (tier ? ` tier-${tier.tone}` : "")}>
        <span className="eyebrow amber">{t("Recommended next step")}</span>
        <span className="triage-symbol">
          <Icon name={tier && tier.tone !== "consult" ? (tier.tone === "self" ? "check" : "alert") : "clock"} size={27} />
        </span>
        <h2>{tier ? tr(tier.title) : t("Prompt RHU consultation")}</h2>
        <p>
          {tier
            ? tr(tier.summary)
            : t("The patient should be assessed at the Rural Health Unit for confirmation and appropriate first-line management.")}
        </p>
        {analysis?.reason === "nevus_malignant_signal" && (
          <p className="triage-reason">
            <Icon name="alert" size={16} />{" "}
            {t("Referred for safety: the lesion looks most like a mole, but the model also found features of a suspicious lesion.")}
          </p>
        )}
        <div className="time-box">
          <small>{t("Suggested timeframe")}</small>
          <strong>{tier ? tr(tier.timeframe) : t("Within the next 2–3 days")}</strong>
        </div>
        <h3>{tier?.tone === "self" ? t("Advice to give") : t("At the consultation")}</h3>
        <ul>
          {(tier
            ? tier.steps
            : [
                "Review symptoms and exposure history",
                "Confirm with clinical examination",
                "Use an NTSP teleconsult if uncertain",
              ]
          ).map((step) => (
            <li key={step}>
              <Icon name="check" size={17} />
              {tr(step)}
            </li>
          ))}
        </ul>
        <div className="urgent-note">
          <Icon name="alert" />
          <p>
            <strong>{t("Seek urgent care sooner if")}</strong>
            <small>
{t("There is rapid spreading, severe pain, fever, facial swelling, or breathing difficulty.")}
</small>
          </p>
        </div>
        <button className="button primary full" onClick={finish}>
{t("Save and finish")}{" "}<Icon name="arrow" size={18} />
        </button>
        <button
          className="button outline full"
          onClick={() =>
            analysis && tier
              ? downloadText(
                  `DermXplain-${caseId}-summary.txt`,
                  [
                    "DermXplain assessment summary",
                    "",
                    `Case: ${caseId}`,
                    `Date: ${when}`,
                    `Most likely: ${className(analysis.top3[0].cls)} (${pct(analysis.top3[0].p)})`,
                    `Top 3: ${analysis.top3.map((t) => `${CLASS_INFO[t.cls].name} ${pct(t.p)}`).join(", ")}`,
                    `Recommended action: ${tier.title} (${tier.timeframe})`,
                    `Model: ${analysis.modelVersion}`,
                    "",
                    "Decision support only—not a confirmed diagnosis.",
                  ].join("\n"),
                )
              : downloadText(
                  "DermXplain-DX-0249-summary.txt",
                  "DermXplain assessment summary\n\nCase: DX–0249\nClassification: Tinea (dermatophytosis)\nConfidence: 82%\nRecommended action: Prompt RHU consultation within 2–3 days\n\nDecision support only—not a confirmed diagnosis.",
                )
          }
        >
          <Icon name="download" size={18} />{" "}{t("Save summary")}
</button>
        <button className="model-link" onClick={() => setModelInfo(true)}>
          <Icon name="info" size={17} />{" "}{t("Model, evidence, and limitations")}
</button>
      </aside>
      <SafetyNote />
      {modelInfo && <ModelInfoModal onClose={() => setModelInfo(false)} />}
    </div>
  );
}

function ModelInfoModal({ onClose }: { onClose: () => void }) {
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <article
        className="model-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="model-title"
        onClick={(event) => event.stopPropagation()}
      >
        <button className="modal-close" aria-label={t("Close model information")} onClick={onClose}>
          <Icon name="close" />
        </button>
        <span className="help-art">
          <Icon name="spark" size={30} />
        </span>
        <span className="eyebrow">{t("Responsible AI")}</span>
        <h2 id="model-title">{t("How this result was produced")}</h2>
        <div className="model-facts">
          <div>
            <small>{t("Classification model")}</small>
            <strong>{t("MobileNetV3-Large · v1.0 (fp16)")}</strong>
          </div>
          <div>
            <small>{t("Visual explanation")}</small>
            <strong>{t("Grad-CAM++")}</strong>
          </div>
          <div>
            <small>{t("Processing")}</small>
            <strong>{t("On-device · No image upload")}</strong>
          </div>
          <div>
            <small>{t("Supported classes")}</small>
            <strong>{t("6 Philippine-prevalent categories")}</strong>
          </div>
        </div>
        <h3>{t("Important limitations")}</h3>
        <ul>
          <li>
            <Icon name="info" size={17} />
{t("The model cannot identify conditions outside its six supported classes.")}
</li>
          <li>
            <Icon name="info" size={17} />
{t("Confidence is not the probability that the diagnosis is correct.")}
</li>
          <li>
            <Icon name="info" size={17} />
{t("Training data may not represent every Filipino skin tone or presentation.")}
</li>
          <li>
            <Icon name="info" size={17} />
{t("The heatmap shows influence, not proof of clinical correctness.")}
</li>
        </ul>
        <div className="modal-caution">
          <Icon name="shield" />
          <p>
{t("A qualified healthcare professional must make the final clinical and referral decision.")}
</p>
        </div>
        <button className="button primary full" onClick={onClose}>
{t("I understand")}
</button>
      </article>
    </div>
  );
}

function HistoryPage({ onStart }: { onStart: () => void }) {
  const [records, setRecords] = useState<CaseRecord[]>(() => loadCases());
  const [query, setQuery] = useState("");
  const [tierFilter, setTierFilter] = useState("all");
  const [dateFilter, setDateFilter] = useState("all");
  const [selected, setSelected] = useState<CaseRecord | null>(null);
  const items = records.map(caseView);
  const now = Date.now();
  const filtered = items.filter(
    (item) =>
      (item.id + " " + item.condition + " " + item.tier + " " + item.location)
        .toLowerCase()
        .includes(query.toLowerCase()) &&
      (tierFilter === "all" || item.tone === tierFilter) &&
      (dateFilter === "all" ||
        now - new Date(item.record.createdAt).getTime() <= Number(dateFilter) * 864e5),
  );
  const thisMonth = records.filter((c) => {
    const d = new Date(c.createdAt);
    const n = new Date();
    return d.getMonth() === n.getMonth() && d.getFullYear() === n.getFullYear();
  }).length;
  const followUp = records.filter((c) => c.tier === "urgent_referral" || c.tier === "emergency_referral").length;
  const exportCases = () =>
    downloadText(
      "DermXplain-case-history.txt",
      [
        "DermXplain local case history",
        "",
        ...items.map(
          (item) =>
            `${item.id} | ${item.date} | ${item.location} | ${item.condition} | ${item.confidence}% | ${item.tier}`,
        ),
        "",
        "Decision support records—not confirmed diagnoses.",
      ].join("\n"),
    );
  const removeAll = () => {
    if (window.confirm(t("Delete all saved results on this device? This cannot be undone."))) {
      setRecords(clearCases());
    }
  };
  return (
    <main id="main-content" className="page">
      <PageIntro
        eyebrow={t("Saved locally")}
        title={t("Case history")}
        description={t("Results saved privately on this device. Photos are never stored, and nothing is uploaded.")}
        action={
          <button className="button primary" onClick={exportCases} disabled={records.length === 0}>
            <Icon name="download" />{" "}{t("Export summary")}
</button>
        }
      />
      <section className="history-overview">
        <div>
          <span className="summary-icon blue">
            <Icon name="history" />
          </span>
          <p>
            <strong>{tr(records.length)}</strong>
            <small>{t("Total assessments")}</small>
          </p>
        </div>
        <div>
          <span className="summary-icon green">
            <Icon name="check" />
          </span>
          <p>
            <strong>{tr(thisMonth)}</strong>
            <small>{t("This month")}</small>
          </p>
        </div>
        <div>
          <span className="summary-icon amber-bg">
            <Icon name="alert" />
          </span>
          <p>
            <strong>{tr(followUp)}</strong>
            <small>{t("Urgent or emergency referral")}</small>
          </p>
        </div>
        <div className="storage-summary">
          <p>
            <strong>{t("Private device storage")}</strong>
            <small>
              {tr(records.length)}{" "}{t("of")}{" "}{tr(CASE_LIMIT)}{" "}{t("case slots used")}
</small>
          </p>
          <span>
            <i style={{ width: `${(records.length / CASE_LIMIT) * 100}%` }}></i>
          </span>
        </div>
      </section>
      <section className="section-card history-card">
        <div className="history-toolbar">
          <label className="search-field">
            <Icon name="search" />
            <input
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder={t("Search by case ID, result, site, or triage…")}
            />
            <span className="sr-only">{t("Search case history")}</span>
          </label>
          <label className="toolbar-select">
            <Icon name="filter" size={18} />
            <select
              aria-label={t("Filter cases by recommended action")}
              value={tierFilter}
              onChange={(event) => setTierFilter(event.target.value)}
            >
              <option value="all">{t("All actions")}</option>
              <option value="self">{t("Self-manageable")}</option>
              <option value="consult">{t("RHU consultation")}</option>
              <option value="urgent">{t("Urgent referral")}</option>
              <option value="emergency">{t("Emergency referral")}</option>
            </select>
            <Icon name="chevron" size={15} />
          </label>
          <label className="toolbar-select">
            <Icon name="calendar" size={18} />
            <select
              aria-label={t("Filter cases by date")}
              value={dateFilter}
              onChange={(event) => setDateFilter(event.target.value)}
            >
              <option value="all">{t("All dates")}</option>
              <option value="7">{t("Last 7 days")}</option>
              <option value="30">{t("Last 30 days")}</option>
            </select>
            <Icon name="chevron" size={15} />
          </label>
        </div>
        <div className="case-table-head">
          <span>{t("Case")}</span>
          <span>{t("Classification")}</span>
          <span>{t("Confidence")}</span>
          <span>{t("Recommended action")}</span>
          <span></span>
        </div>
        <div className="history-list">
          {filtered.map((item, index) => (
            <article className="history-row" key={item.id}>
              <div className="history-case">
                <span className={"case-art art-" + (index % 3)}>
                  <Icon name="scan" />
                </span>
                <p>
                  <strong>{tr(item.id)}</strong>
                  <small>
                    {tr(item.date)} · {tr(item.location)}
                  </small>
                </p>
              </div>
              <div className="history-condition">
                <strong>{tr(item.condition)}</strong>
                <small>{item.record.uncertain ? t("Uncertain result") : t("Image assessment completed")}</small>
              </div>
              <div className="confidence-cell">
                <strong>{tr(item.confidence)}%</strong>
                <span>
                  <i style={{ width: item.confidence + "%" }}></i>
                </span>
              </div>
              <span className={"tier " + item.tone}>{tr(item.tier)}</span>
              <button
                className="row-action"
                aria-label={"View " + item.id}
                onClick={() => setSelected(item.record)}
              >
                <Icon name="arrow" />
              </button>
            </article>
          ))}
        </div>
        {records.length === 0 ? (
          <div className="empty-state">
            <Icon name="history" size={30} />
            <h3>{t("No saved assessments yet")}</h3>
            <p>{t("Finish an assessment with “Save and finish”. Only the result is kept, never the photo.")}</p>
            <button className="button primary" onClick={onStart}>
              <Icon name="scan" />{" "}{t("Start an assessment")}
</button>
          </div>
        ) : (
          filtered.length === 0 && (
            <div className="empty-state">
              <Icon name="search" size={30} />
              <h3>{t("No matching cases")}</h3>
              <p>{t("Try a different case ID, condition, or triage term.")}</p>
            </div>
          )
        )}
        {records.length > 0 && (
          <div className="history-footer">
            <button className="text-link danger" onClick={removeAll}>
{t("Delete all saved results")}
</button>
          </div>
        )}
      </section>
      <SafetyNote compact />
      {selected && (
        <CaseModal
          record={selected}
          onClose={() => setSelected(null)}
          onDelete={() => {
            setRecords(deleteCase(selected.id));
            setSelected(null);
          }}
        />
      )}
    </main>
  );
}

function CaseModal({
  record,
  onClose,
  onDelete,
}: {
  record: CaseRecord;
  onClose: () => void;
  onDelete: () => void;
}) {
  const view = caseView(record);
  const tier = TIER_INFO[record.tier];
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <article
        className="condition-modal case-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="case-title"
        onClick={(event) => event.stopPropagation()}
      >
        <button className="modal-close" aria-label={t("Close")} onClick={onClose}>
          <Icon name="close" />
        </button>
        <span className="condition-type">
          {tr(view.id)} · {tr(view.date)}
        </span>
        <h2 id="case-title">{tr(view.condition)}</h2>
        <h3>
          {tr(view.confidence)}{t("% confidence")}{record.uncertain ? t(" · uncertain") : ""}
        </h3>
        <span className={"tier " + view.tone}>{tr(view.tier)}</span>
        <h4>{t("Top 3 results")}</h4>
        <ul className="case-top3">
          {record.top3.map((t) => (
            <li key={t.cls}>
              <span>{tr(className(t.cls))}</span>
              <strong>{Math.round(t.p * 100)}%</strong>
            </li>
          ))}
        </ul>
        <h4>{t("Recommended next steps")}</h4>
        <ul>
          {tier.steps.map((step) => (
            <li key={step}>
              <Icon name="check" size={17} />
              {tr(step)}
            </li>
          ))}
        </ul>
        <div className="profile-details">
          <div>
            <small>{t("Body site")}</small>
            <strong>{record.location || "Not recorded"}</strong>
          </div>
          <div>
            <small>{t("Duration")}</small>
            <strong>{record.duration || "Not recorded"}</strong>
          </div>
          <div>
            <small>{t("Model")}</small>
            <strong>{tr(record.modelVersion)}</strong>
          </div>
        </div>
        <div className="modal-caution">
          <Icon name="info" />
          <p>{t("The photo was not saved. This record is decision support, not a confirmed diagnosis.")}</p>
        </div>
        <button className="button outline full" onClick={onDelete}>
{t("Delete this record")}
</button>
      </article>
    </div>
  );
}

function GuidePage({ onStart }: { onStart: () => void }) {
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState("All");
  const [selected, setSelected] = useState<(typeof conditions)[number] | null>(null);
  const categories = ["All", "Infectious", "Inflammatory", "Lesions"];
  const filtered = conditions.filter(
    (item) =>
      (category === "All" ||
        (category === "Lesions"
          ? !["Infectious", "Inflammatory"].includes(item.type)
          : item.type === category)) &&
      (item.name + " " + (item.subtitle || "") + " " + item.summary)
        .toLowerCase()
        .includes(query.toLowerCase()),
  );
  return (
    <main id="main-content" className="page">
      <PageIntro
        eyebrow={t("Clinical reference")}
        title={t("Condition guide")}
        description={t("Plain-language reference information for the six skin-condition classes supported by DermXplain.")}
        action={
          <button className="button primary" onClick={onStart}>
            <Icon name="scan" />{" "}{t("Start assessment")}
</button>
        }
      />
      <section className="guide-search">
        <label className="search-field large">
          <Icon name="search" />
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder={t("Search conditions or visual signs…")}
          />
          <span className="sr-only">{t("Search condition guide")}</span>
        </label>
        <div className="category-tabs">
          {categories.map((item) => (
            <button
              className={category === item ? "active" : ""}
              onClick={() => setCategory(item)}
              key={item}
            >
              {tr(item)}
            </button>
          ))}
        </div>
      </section>
      <section className="condition-grid">
        {filtered.map((item, index) => (
          <article className="condition-card" key={item.name}>
            <div className={"condition-visual " + item.color}>
              <GuidePhoto src={item.image} alt={`${t("Example of")} ${tr(item.name)}`} />
              <span>{String(index + 1).padStart(2, "0")}</span>
            </div>
            <div className="condition-body">
              <span className="condition-type">{tr(item.type)}</span>
              <h2>{tr(item.name)}</h2>
              {item.subtitle && <small>{tr(item.subtitle)}</small>}
              <p>{tr(item.summary)}</p>
              <button className="text-link" onClick={() => setSelected(item)}>
{t("View signs and guidance")}{" "}<Icon name="arrow" size={17} />
              </button>
            </div>
          </article>
        ))}
      </section>
      {filtered.length === 0 && (
        <div className="empty-state guide-empty">
          <Icon name="search" size={30} />
          <h3>{t("No conditions found")}</h3>
          <p>{t("Try another search term or category.")}</p>
        </div>
      )}
      <section className="triage-guide">
        <div className="section-title">
          <div>
            <span className="eyebrow">{t("Action framework")}</span>
            <h2>{t("Four levels of triage guidance")}</h2>
            <p>{t("The recommendation combines classification confidence with safety-focused rules.")}</p>
          </div>
        </div>
        <div className="tier-grid">
          <div className="self">
            <span>01</span>
            <h3>{t("Self-manageable")}</h3>
            <p>{t("Education and monitoring, with return advice if the lesion changes.")}</p>
          </div>
          <div className="consult">
            <span>02</span>
            <h3>{t("Prompt RHU consultation")}</h3>
            <p>{t("Assessment and first-line management at the local health unit.")}</p>
          </div>
          <div className="urgent">
            <span>03</span>
            <h3>{t("Urgent referral")}</h3>
            <p>{t("Dermatology review at the next available specialist appointment.")}</p>
          </div>
          <div className="emergency">
            <span>04</span>
            <h3>{t("Emergency referral")}</h3>
            <p>{t("Expedited specialist consultation and biopsy consideration.")}</p>
          </div>
        </div>
      </section>
      <SafetyNote />
      {selected && (
        <div className="modal-backdrop" onClick={() => setSelected(null)}>
          <article
            className="condition-modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="condition-title"
            onClick={(event) => event.stopPropagation()}
          >
            <button className="modal-close" aria-label={t("Close")} onClick={() => setSelected(null)}>
              <Icon name="close" />
            </button>
            <figure className={"condition-modal-photo " + selected.color}>
              <GuidePhoto src={selected.image} alt={`${t("Example of")} ${tr(selected.name)}`} />
              <figcaption>{tr(selected.credit)}</figcaption>
            </figure>
            <span className="condition-type">{tr(selected.type)}</span>
            <h2 id="condition-title">{tr(selected.name)}</h2>
            {selected.subtitle && <h3>{tr(selected.subtitle)}</h3>}
            <p>{tr(selected.summary)}</p>
            <h4>{t("Common visual signs")}</h4>
            <ul>
              {selected.signs.map((sign) => (
                <li key={sign}>
                  <Icon name="check" size={17} />
                  {tr(sign)}
                </li>
              ))}
            </ul>
            <div className="modal-caution">
              <Icon name="info" />
              <p>
{t("Visual signs can overlap across conditions. Use this guide as a reference—not as a standalone diagnosis.")}
</p>
            </div>
            <button
              className="button primary full"
              onClick={() => {
                setSelected(null);
                onStart();
              }}
            >
{t("Start an assessment")}
</button>
          </article>
        </div>
      )}
    </main>
  );
}

function SafetyNote({ compact = false }: { compact?: boolean }) {
  return (
    <div className={"safety-note " + (compact ? "compact" : "")}>
      <Icon name="shield" />
      <p>
        <strong>{t("Clinical decision support—not a diagnosis.")}</strong>
        <span>
          {" "}
{t("Always consider the patient’s history, symptoms, and full clinical presentation. If the patient appears acutely unwell, follow your RHU emergency protocol.")}
</span>
      </p>
    </div>
  );
}

function AccessibilityPanel({
  largeText,
  highContrast,
  reduceMotion,
  onToggle,
  onClose,
}: {
  largeText: boolean;
  highContrast: boolean;
  reduceMotion: boolean;
  onToggle: (key: "largeText" | "highContrast" | "reduceMotion") => void;
  onClose: () => void;
}) {
  const options = [
    {
      key: "largeText" as const,
      title: "Larger text",
      desc: "Increase text size across the interface",
      icon: "Aa",
    },
    {
      key: "highContrast" as const,
      title: "High contrast",
      desc: "Strengthen colors, borders, and controls",
      icon: "◐",
    },
    {
      key: "reduceMotion" as const,
      title: "Reduce motion",
      desc: "Minimize transitions and movement",
      icon: "→",
    },
  ];
  const values = { largeText, highContrast, reduceMotion };
  return (
    <div className="panel-backdrop" onClick={onClose}>
      <aside
        className="access-panel"
        role="dialog"
        aria-modal="true"
        aria-labelledby="access-title"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="panel-head">
          <span>
            <Icon name="accessibility" size={25} />
          </span>
          <div>
            <small>{t("Display preferences")}</small>
            <h2 id="access-title">{t("Accessibility")}</h2>
          </div>
          <button
            className="modal-close"
            onClick={onClose}
            aria-label={t("Close accessibility settings")}
          >
            <Icon name="close" />
          </button>
        </div>
        <p>{t("Adjust the interface for more comfortable reading. Changes apply immediately.")}</p>
        <div className="access-options">
          {options.map((option) => (
            <button
              key={option.key}
              className={values[option.key] ? "selected" : ""}
              onClick={() => onToggle(option.key)}
              aria-pressed={values[option.key]}
            >
              <i>{tr(option.icon)}</i>
              <span>
                <strong>{tr(option.title)}</strong>
                <small>{tr(option.desc)}</small>
              </span>
              <b>
                <i></i>
              </b>
            </button>
          ))}
        </div>
        <div className="access-note">
          <Icon name="info" />
          <p>
{t("DermXplain supports keyboard navigation, screen readers, visible focus indicators, and comfortable touch targets.")}
</p>
        </div>
        <button className="button primary full" onClick={onClose}>
{t("Apply preferences")}
</button>
      </aside>
    </div>
  );
}

function HelpModal({ onClose }: { onClose: () => void }) {
  const [view, setView] = useState<"menu" | "quick" | "privacy">("menu");
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <article
        className="help-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="help-title"
        onClick={(event) => event.stopPropagation()}
      >
        <button className="modal-close" onClick={onClose} aria-label={t("Close help")}>
          <Icon name="close" />
        </button>
        {view === "menu" && (
          <>
            <span className="help-art">
              <Icon name="help" size={31} />
            </span>
            <h2 id="help-title">{t("How can we help?")}</h2>
            <p>
{t("DermXplain guides you through every assessment. For clinical concerns, follow your RHU protocols. For technical support, contact your system administrator.")}
</p>
            <div className="help-links">
              <button onClick={() => setView("quick")}>
                <Icon name="book" />
{t("Read the quick-start guide")}
<Icon name="arrow" size={17} />
              </button>
              <button onClick={() => setView("privacy")}>
                <Icon name="shield" />
{t("Review privacy and safety")}
<Icon name="arrow" size={17} />
              </button>
            </div>
          </>
        )}
        {view === "quick" && (
          <>
            <button className="modal-back-button" onClick={() => setView("menu")}>
{t("← Help center")}
</button>
            <span className="help-art">
              <Icon name="book" size={31} />
            </span>
            <h2 id="help-title">{t("Quick-start guide")}</h2>
            <p>{t("Complete a safe assessment in four clear steps.")}</p>
            <div className="quick-guide-list">
              <div>
                <b>1</b>
                <span>
                  <strong>{t("Check urgent warning signs")}</strong>
                  <small>{t("Follow RHU emergency protocol before using the classifier.")}</small>
                </span>
              </div>
              <div>
                <b>2</b>
                <span>
                  <strong>{t("Add a clear image")}</strong>
                  <small>{t("Use even light, steady focus, and include nearby healthy skin.")}</small>
                </span>
              </div>
              <div>
                <b>3</b>
                <span>
                  <strong>{t("Add clinical context")}</strong>
                  <small>{t("Record body location, duration, symptoms, and warning signs.")}</small>
                </span>
              </div>
              <div>
                <b>4</b>
                <span>
                  <strong>{t("Review before acting")}</strong>
                  <small>{t("Check confidence, the heatmap, limitations, and triage guidance.")}</small>
                </span>
              </div>
            </div>
          </>
        )}
        {view === "privacy" && (
          <>
            <button className="modal-back-button" onClick={() => setView("menu")}>
{t("← Help center")}
</button>
            <span className="help-art">
              <Icon name="shield" size={31} />
            </span>
            <h2 id="help-title">{t("Privacy and safety")}</h2>
            <p>
{t("DermXplain is designed to minimize patient-data exposure and support—not replace—clinical judgment.")}
</p>
            <div className="privacy-list">
              <div>
                <Icon name="lock" />
                <p>
                  <strong>{t("On-device processing")}</strong>
                  <small>
{t("Images are analyzed locally and are not uploaded to an external server.")}
</small>
                </p>
              </div>
              <div>
                <Icon name="history" />
                <p>
                  <strong>{t("Local case history")}</strong>
                  <small>
{t("Assessment records remain on this device and should use anonymous case IDs.")}
</small>
                </p>
              </div>
              <div>
                <Icon name="alert" />
                <p>
                  <strong>{t("Emergency care comes first")}</strong>
                  <small>{t("Never delay urgent evaluation while waiting for image analysis.")}</small>
                </p>
              </div>
              <div>
                <Icon name="eye" />
                <p>
                  <strong>{t("Human oversight is required")}</strong>
                  <small>{t("A qualified healthcare professional makes the final decision.")}</small>
                </p>
              </div>
            </div>
            <div className="modal-caution">
              <Icon name="info" />
              <p>
{t("Before real deployment, local retention, deletion, consent, and device-security policies must be approved by the responsible institution.")}
</p>
            </div>
          </>
        )}
        <button className="button primary full" onClick={onClose}>
          {view === "menu" ? t("Done") : t("Close guide")}
        </button>
      </article>
    </div>
  );
}

function ProfileModal({ onClose }: { onClose: () => void }) {
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <article
        className="profile-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="profile-title"
        onClick={(event) => event.stopPropagation()}
      >
        <button className="modal-close" onClick={onClose} aria-label={t("Close profile")}>
          <Icon name="close" />
        </button>
        <span className="profile-avatar-large">{t("AM")}</span>
        <h2 id="profile-title">{t("Alex Mendoza")}</h2>
        <p>{t("RHU Health Worker · Davao Region")}</p>
        <div className="profile-details">
          <div>
            <small>{t("Preferred language")}</small>
            <strong>{t("English")}</strong>
          </div>
          <div>
            <small>{t("Local case storage")}</small>
            <strong>{tr(loadCases().length)}{" "}{t("of")}{" "}{tr(CASE_LIMIT)}{" "}{t("cases")}</strong>
          </div>
          <div>
            <small>{t("Offline model")}</small>
            <strong className="ready-text">{t("Ready")}</strong>
          </div>
        </div>
        <div className="modal-caution">
          <Icon name="lock" />
          <p>{t("This prototype stores preferences and draft progress only on this device.")}</p>
        </div>
        <button className="button primary full" onClick={onClose}>
{t("Done")}
</button>
      </article>
    </div>
  );
}

/**
 * The LiteRT runtime picks one of several WASM builds at startup. On the very first visit it loads
 * before the service worker controls the page, so fetch the files it used again through the
 * service worker, which stores them (CacheFirst) for offline use.
 */
async function cacheRuntimeFiles() {
  if (!("serviceWorker" in navigator)) return;
  await navigator.serviceWorker.ready;
  if (!navigator.serviceWorker.controller) {
    await new Promise<void>((resolve) => {
      navigator.serviceWorker.addEventListener("controllerchange", () => resolve(), { once: true });
      window.setTimeout(resolve, 10000);
    });
  }
  const urls = performance
    .getEntriesByType("resource")
    .map((e) => e.name)
    .filter((u) => u.includes("/litert-wasm/"));
  await Promise.all([...new Set(urls)].map((u) => fetch(u).catch(() => undefined)));
}

/** App-wide status: new-version prompt, offline readiness, and unsupported-browser warning. */
function AppStatus() {
  const {
    needRefresh: [needRefresh, setNeedRefresh],
    offlineReady: [offlineReady, setOfflineReady],
    updateServiceWorker,
  } = useRegisterSW();
  const [modelReady, setModelReady] = useState(false);
  const supported = typeof WebAssembly === "object";
  useEffect(() => {
    if (!supported) return;
    // Load the model and WASM runtime soon after launch so they are cached for offline use,
    // even if the first assessment happens later without a signal.
    const id = window.setTimeout(() => {
      ensureModel()
        .then(async () => {
          await cacheRuntimeFiles();
          setModelReady(true);
        })
        .catch(() => undefined);
    }, 1500);
    return () => window.clearTimeout(id);
  }, [supported]);
  useEffect(() => {
    if (!offlineReady || !modelReady) return;
    const id = window.setTimeout(() => setOfflineReady(false), 5000);
    return () => window.clearTimeout(id);
  }, [offlineReady, modelReady, setOfflineReady]);
  if (!supported) {
    return (
      <div className="app-status warning" role="alert">
        <Icon name="alert" size={18} />
        <span>{t("This browser cannot run the on-device model. Please open DermXplain in an up-to-date Chrome browser.")}</span>
      </div>
    );
  }
  if (needRefresh) {
    return (
      <div className="app-status" role="status">
        <span>{t("A new version of DermXplain is available.")}</span>
        <button className="button primary small" onClick={() => updateServiceWorker(true)}>{t("Update")}</button>
        <button className="button ghost small" onClick={() => setNeedRefresh(false)}>{t("Later")}</button>
      </div>
    );
  }
  if (offlineReady && modelReady) {
    return (
      <div className="app-status ok" role="status">
        <Icon name="check" size={18} />
        <span>{t("Ready to work offline.")}</span>
      </div>
    );
  }
  return null;
}

export default function App() {
  const [page, setPage] = useState<Page>("home");
  const [resultMode, setResultMode] = useState(false);
  const [uncertainMode, setUncertainMode] = useState(false);
  const [accessibilityOpen, setAccessibilityOpen] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [language, setLanguage] = useState<Language>(() => {
    const saved = localStorage.getItem("dermxplain-language");
    return saved === "ceb" || saved === "fil" ? saved : "en";
  });
  setLang(language); // module-level translator follows the chosen language on every render
  const [prefs, setPrefs] = useState({
    largeText: false,
    highContrast: false,
    reduceMotion: false,
  });
  const go = (next: Page) => {
    setResultMode(false);
    setUncertainMode(false);
    setPage(next);
    window.scrollTo({ top: 0, behavior: prefs.reduceMotion ? "auto" : "smooth" });
  };
  useEffect(() => {
    document.documentElement.lang = language;
    localStorage.setItem("dermxplain-language", language);
  }, [language]);
  const classes = [
    "app",
    prefs.largeText ? "large-text" : "",
    prefs.highContrast ? "high-contrast" : "",
    prefs.reduceMotion ? "reduce-motion" : "",
  ]
    .filter(Boolean)
    .join(" ");
  return (
    <div className={classes}>
      <Header
        page={page}
        language={language}
        onPage={go}
        onLanguage={setLanguage}
        onAccessibility={() => setAccessibilityOpen(true)}
        onHelp={() => setHelpOpen(true)}
        onProfile={() => setProfileOpen(true)}
      />
      {page === "home" && <HomePage language={language} onPage={go} />}
      {page === "assessment" && (
        <AssessmentPage
          key={resultMode ? (uncertainMode ? "uncertain" : "result") : "new"}
          initialStage={resultMode ? "result" : "safety"}
          initialUncertain={uncertainMode}
          onDone={() => go("home")}
        />
      )}
      {page === "history" && <HistoryPage onStart={() => go("assessment")} />}
      {page === "guide" && <GuidePage onStart={() => go("assessment")} />}
      <nav className="mobile-nav" aria-label={t("Mobile navigation")}>
        {nav.map((item, index) => (
          <button
            key={item.id}
            className={page === item.id ? "active" : ""}
            onClick={() => go(item.id)}
            aria-current={page === item.id ? "page" : undefined}
          >
            <Icon name={item.icon} />
            <span>{tr(localized[language].short[index])}</span>
          </button>
        ))}
      </nav>
      {accessibilityOpen && (
        <AccessibilityPanel
          {...prefs}
          onToggle={(key) => setPrefs((current) => ({ ...current, [key]: !current[key] }))}
          onClose={() => setAccessibilityOpen(false)}
        />
      )}
      {helpOpen && <HelpModal onClose={() => setHelpOpen(false)} />}
      {profileOpen && <ProfileModal onClose={() => setProfileOpen(false)} />}
      <AppStatus />
    </div>
  );
}
