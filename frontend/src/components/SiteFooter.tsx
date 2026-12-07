import { API_DOCS_URL } from '../config';
import type { MouseEvent } from 'react';

type SiteFooterProps = {
  onNavigate: (pageId: string, sectionId?: string) => void;
};

const GITHUB_URL = 'https://github.com/AbhiramAmaravadi/signbridge';
const UW_URL = 'https://www.wisc.edu/';
const SAIL_URL = 'https://cdis.wisc.edu/preparing-students-for-the-ai-era-cdis-and-openai-launch-sail/';

export function SiteFooter({ onNavigate }: SiteFooterProps) {
  const go = (pageId: string, sectionId?: string) => (event: MouseEvent<HTMLAnchorElement>) => {
    event.preventDefault();
    onNavigate(pageId, sectionId);
  };

  return (
    <footer className="site-footer on-dark" aria-labelledby="site-footer-title">
      <div className="site-footer-inner section-shell">
        <div className="site-footer-grid">
          <section className="site-footer-intro">
            <a className="site-footer-brand" href="#overview" onClick={go('overview')}>
              <img src="/logo.png" alt="" width={36} height={36} />
              <span id="site-footer-title">SignBridge</span>
            </a>
            <p>
              A student-built research prototype exploring how spatial AI can make
              everyday communication more expressive and accessible.
            </p>
            <span className="site-footer-status"><i /> Research prototype</span>
          </section>

          <nav className="site-footer-column" aria-label="Product">
            <h2>Product</h2>
            <a href="#overview" onClick={go('overview')}>Overview</a>
            <a href="#demo" onClick={go('demo')}>Live demo</a>
            <a href="#features" onClick={go('features')}>Features</a>
            <a href="#team" onClick={go('team')}>Team</a>
          </nav>

          <nav className="site-footer-column" aria-label="Explore">
            <h2>Explore</h2>
            <a href="#how-it-works" onClick={go('overview', 'how-it-works')}>How it works</a>
            <a href="#industries" onClick={go('overview', 'industries')}>Where it applies</a>
            <a href="#practice" onClick={go('demo', 'practice')}>Guided practice</a>
            <a href="#partners" onClick={go('overview', 'partners')}>Built with</a>
          </nav>

          <nav className="site-footer-column" aria-label="Resources">
            <h2>Resources</h2>
            <a href={GITHUB_URL} target="_blank" rel="noreferrer">GitHub repository <span aria-hidden="true">↗</span></a>
            <a href={API_DOCS_URL} target="_blank" rel="noreferrer">API documentation <span aria-hidden="true">↗</span></a>
            <a href={UW_URL} target="_blank" rel="noreferrer">UW–Madison <span aria-hidden="true">↗</span></a>
            <a href={SAIL_URL} target="_blank" rel="noreferrer">SAIL program <span aria-hidden="true">↗</span></a>
          </nav>
        </div>

        <div className="site-footer-bottom">
          <span>© 2026 SignBridge</span>
          <span>Built for a more expressive web.</span>
          <a href="#overview" onClick={go('overview')}>Back to top <span aria-hidden="true">↑</span></a>
        </div>
      </div>
    </footer>
  );
}
