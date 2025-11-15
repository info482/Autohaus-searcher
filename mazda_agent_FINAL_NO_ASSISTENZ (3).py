"""
MAZDA AGENT - FINAL (mit ausführlichem Logging)
Log-Datei: mazda_agent.log
"""

import os
import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.graph import StateGraph, END
from typing import TypedDict, List
import re
import time
from urllib.parse import urljoin, urlparse
from datetime import datetime
import logging

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from bs4 import BeautifulSoup

# ============== LOGGING SETUP ==============

# Erstelle Logger
logger = logging.getLogger('MazdaAgent')
logger.setLevel(logging.DEBUG)

# Datei-Handler (alles loggen)
log_filename = f"mazda_agent_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
file_handler = logging.FileHandler(log_filename, encoding='utf-8')
file_handler.setLevel(logging.DEBUG)
file_formatter = logging.Formatter(
    '%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
file_handler.setFormatter(file_formatter)

# Console-Handler (nur wichtiges)
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_formatter = logging.Formatter('%(message)s')
console_handler.setFormatter(console_formatter)

# Füge Handler hinzu
logger.addHandler(file_handler)
logger.addHandler(console_handler)

# Working Directory
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

# API Key (bitte eintragen!)
os.environ["OPENAI_API_KEY"] = "DEIN-API-KEY-HIER"

# ============== CONFIG ==============
MAZDA_CONFIG = {
    "name": "MAZDA",
    "domain_patterns": [
        "mazda-autohaus", "mazda.de", "auto-eder.de",
        "mazda-partner", "autopark", "mazda"
    ],
    "crawl_start_paths": [
        "/ueber-uns", "/ueber-uns/", "/unternehmen",
        "/kontakt", "/team", ""
    ],
    "team_link_keywords": [
        "team", "ansprechpartner", "mitarbeiter", "kontakt",
        "unser-team", "ihr-team", "geschäftsleitung"
    ]
}

# ============== STATE ==============

class AgentState(TypedDict):
    autohauseintrag: dict
    website: str
    team_pages: List[str]
    ansprechpartner: List[dict]
    result_entry: dict
    needs_manual_work: bool

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1)
duck = DuckDuckGoSearchRun()

# ============== HELPER ==============

def is_mazda_website(url: str) -> bool:
    url_lower = url.lower()
    result = any(p in url_lower for p in MAZDA_CONFIG["domain_patterns"])
    logger.debug(f"  is_mazda_website('{url}') = {result}")
    return result

def is_relevant_position(position_text):
    if not position_text:
        return True
    position_lower = position_text.lower()
    keywords = [
        # Führung
        'geschäftsführer', 'geschäftsführung', 'geschäftsführend',
        'gesellschafter', 'inhaber', 'eigentümer',
        'leiter', 'leiterin',
        # Verkauf
        'verkauf', 'verkäufer', 'verkaufsberater', 'vertrieb'
    ]
    result = any(k in position_lower for k in keywords)
    logger.debug(f"  is_relevant_position('{position_text[:30]}...') = {result}")
    return result

def is_team_link(url_text):
    text_lower = url_text.lower()
    return any(k in text_lower for k in MAZDA_CONFIG["team_link_keywords"])

def find_team_links(soup, base_url):
    logger.debug(f"  find_team_links() started")
    team_links = set()
    all_links = soup.find_all('a', href=True)
    logger.debug(f"  Found {len(all_links)} total links on page")
    
    for link in all_links:
        href = link.get('href', '')
        link_text = link.get_text(strip=True).lower()
        
        if is_team_link(href) or is_team_link(link_text):
            full_url = urljoin(base_url, href)
            if urlparse(full_url).netloc == urlparse(base_url).netloc:
                team_links.add(full_url)
                logger.debug(f"    Team-Link gefunden: {full_url}")
    
    logger.debug(f"  find_team_links() → {len(team_links)} Team-Links")
    return list(team_links)

def crawl_for_team_pages(base_url, driver):
    logger.info(f"🔍 Crawle nach Team-Seiten...")
    found_team_urls = set()
    
    for start_path in MAZDA_CONFIG["crawl_start_paths"]:
        crawl_url = base_url.rstrip('/') + start_path
        logger.debug(f"  Teste: {crawl_url}")
        
        try:
            driver.get(crawl_url)
            handle_cookie_banner(driver)
            time.sleep(1.5)
            
            html = driver.page_source
            soup = BeautifulSoup(html, 'html.parser')
            
            team_links = find_team_links(soup, base_url)
            
            if team_links:
                logger.info(f"   ✅ {len(team_links)} Links in {start_path}")
                found_team_urls.update(team_links)
                if len(found_team_urls) >= 5:
                    logger.debug(f"  Genug Links gefunden - stoppe Crawling")
                    break
        except Exception as e:
            logger.debug(f"  Fehler bei {crawl_url}: {e}")
            continue
    
    if not found_team_urls:
        logger.warning(f"  Keine Team-Links gefunden - nutze Fallback")
        parsed = urlparse(base_url)
        base = f"{parsed.scheme}://{parsed.netloc}"
        return [
            base + "/ueber-uns/autohaus/unser-team/",
            base + "/team/",
            base + "/kontakt/"
        ]
    
    result = list(found_team_urls)[:5]
    logger.info(f"   ✅ {len(result)} URLs (begrenzt auf 5)")
    return result

# ============== SELENIUM ==============

def setup_selenium_driver():
    logger.debug("  setup_selenium_driver() started")
    options = Options()
    options.add_argument('--headless')
    options.add_argument('--no-sandbox')
    options.add_argument('--disable-dev-shm-usage')
    options.add_argument('--disable-gpu')
    options.add_argument('--disable-logging')
    options.add_argument('--log-level=3')
    options.add_experimental_option('excludeSwitches', ['enable-logging'])
    options.add_argument('user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36')
    driver = webdriver.Chrome(options=options)
    driver.set_page_load_timeout(15)
    logger.debug("  Selenium driver created")
    return driver

def handle_cookie_banner(driver):
    logger.debug("  handle_cookie_banner() started")
    try:
        time.sleep(1.5)
        buttons = driver.find_elements(By.TAG_NAME, 'button')
        for button in buttons:
            if 'akzeptieren' in button.text.lower():
                button.click()
                logger.debug("    Cookie-Banner akzeptiert")
                time.sleep(0.5)
                return True
    except Exception as e:
        logger.debug(f"    Cookie-Banner-Fehler: {e}")
    return False

def extract_from_container(container_text, email):
    logger.debug(f"  extract_from_container() für {email}")
    
    # Name
    name_pattern = r'^([A-ZÄÖÜ][a-zäöüß]+)\s+([A-ZÄÖÜ][a-zäöüß]+)'
    name_match = re.search(name_pattern, container_text)
    
    if not name_match:
        name_pattern_nospace = r'^([A-ZÄÖÜ][a-zäöüß]+)([A-ZÄÖÜ][a-zäöüß]+)'
        name_match = re.search(name_pattern_nospace, container_text)
    
    if not name_match:
        logger.debug(f"    Kein Name gefunden")
        return None
    
    name = f"{name_match.group(1)} {name_match.group(2)}"
    logger.debug(f"    Name: {name}")
    
    # Telefon
    phone_patterns = [
        r'(\+49[\s\-/]?\d{2,4}[\s\-/]?\d{3,10})',
        r'(0\d{2,4}[\s\-/]?\d{3,10})',
    ]
    phone = ''
    for pattern in phone_patterns:
        phone_match = re.search(pattern, container_text)
        if phone_match:
            phone = phone_match.group(1)
            logger.debug(f"    Telefon: {phone}")
            break
    
    # Position
    text_after_name = container_text[len(name):].strip()
    if phone:
        text_after_name = text_after_name.replace(phone, '')
    text_after_name = text_after_name.replace(email, '')
    text_after_name = re.sub(r'[\s\-/]*\d{1,4}$', '', text_after_name)
    
    position = text_after_name.strip()
    if position:
        position = position.split('\n')[0][:100].strip()
        position = re.sub(r'[\d\s\-/]+$', '', position).strip()
        logger.debug(f"    Position: {position}")
    
    return {
        'name': name,
        'position': position,
        'email': email,
        'telefon': phone,
        'mobil': ''
    }

def scrape_page_selenium(url, driver):
    logger.debug(f"  scrape_page_selenium('{url}')")
    try:
        driver.get(url)
        handle_cookie_banner(driver)
        time.sleep(2)
        
        html = driver.page_source
        soup = BeautifulSoup(html, 'html.parser')
        
        for element in soup(['script', 'style', 'nav', 'footer', 'header']):
            element.decompose()
        
        text_content = soup.get_text(separator=' ', strip=True)
        
        if len(text_content) < 100:
            logger.debug(f"    Zu wenig Content: {len(text_content)} Zeichen")
            return None
        
        logger.debug(f"    Content geladen: {len(text_content)} Zeichen")
        return soup
    except Exception as e:
        logger.debug(f"    Fehler: {e}")
        return None

def extract_employees_from_page(soup):
    logger.debug(f"  extract_employees_from_page() started")
    employees = []
    email_links = soup.find_all('a', href=lambda x: x and 'mailto:' in x)
    logger.debug(f"    {len(email_links)} E-Mail-Links gefunden")
    
    for email_link in email_links:
        email = email_link.get('href', '').replace('mailto:', '').split('?')[0].strip()
        logger.debug(f"    Verarbeite: {email}")
        
        parent = email_link.parent
        for level in range(5):
            if parent is None:
                break
            
            container_text = parent.get_text(strip=True)
            
            if 50 <= len(container_text) <= 300:
                employee = extract_from_container(container_text, email)
                
                if employee and employee.get('name'):
                    if is_relevant_position(employee.get('position', '')):
                        employees.append(employee)
                        logger.debug(f"      ✅ Mitarbeiter hinzugefügt: {employee['name']}")
                        break
            
            parent = parent.parent
    
    logger.debug(f"  extract_employees_from_page() → {len(employees)} Mitarbeiter")
    return employees

# ============== AGENT NODES ==============

def url_finder(state: AgentState) -> AgentState:
    logger.info("🌐 url_finder() started")
    existing_url = state["autohauseintrag"].get("Web", "").strip()
    
    if existing_url and existing_url.startswith("http"):
        logger.debug(f"  Vorhandene URL: {existing_url}")
        if is_mazda_website(existing_url):
            logger.info(f"✅ MAZDA-Website: {existing_url[:50]}...")
            return {**state, "website": existing_url}
        else:
            logger.info(f"⚠️  Keine MAZDA-Seite")
    
    name = state["autohauseintrag"]["Name"]
    logger.info(f"🔍 Suche MAZDA-Website für: {name}")
    
    try:
        query = f"{name} Mazda Autohaus"
        logger.debug(f"  DuckDuckGo Query: '{query}'")
        result = duck.run(query)
        logger.debug(f"  Suchergebnis: {result[:200]}...")
        
        match = re.search(r"https?://[^\s,\)]+", result)
        url = match.group(0) if match else ""
        url = re.sub(r'[,\.\)\]]+$', '', url)
        
        logger.debug(f"  Extrahierte URL: {url}")
        
        if is_mazda_website(url):
            logger.info(f"✅ Gefunden: {url[:50]}...")
            return {**state, "website": url}
        else:
            logger.warning(f"⚠️  Gefundene URL ist keine MAZDA-Seite")
            return {**state, "website": "", "needs_manual_work": True}
    except Exception as e:
        logger.error(f"❌ Fehler bei URL-Suche: {e}")
        return {**state, "website": "", "needs_manual_work": True}

def team_page_finder(state: AgentState) -> AgentState:
    logger.info("📋 team_page_finder() started")
    url = state["website"]
    
    if not url:
        logger.warning("  Keine Website vorhanden")
        return {**state, "team_pages": [], "needs_manual_work": True}
    
    # ✨ DIREKT zur Team-URL - das ist IMMER die richtige!
    parsed = urlparse(url)
    base = f"{parsed.scheme}://{parsed.netloc}"
    
    team_urls = [
        base + "/ueber-uns/autohaus/unser-team/",  # 🏆 DIE URL die IMMER funktioniert!
    ]
    
    logger.info(f"✅ {len(team_urls)} URL (direkt)")
    return {**state, "team_pages": team_urls}

def employee_scraper(state: AgentState) -> AgentState:
    logger.info("👥 employee_scraper() started")
    team_urls = state["team_pages"]
    
    if not team_urls:
        logger.warning("  Keine Team-URLs vorhanden")
        return {**state, "ansprechpartner": [], "needs_manual_work": True}
    
    logger.info(f"🏭 Scrapt {len(team_urls)} Seiten...")
    
    driver = setup_selenium_driver()
    all_employees = []
    
    try:
        for i, url in enumerate(team_urls, 1):
            logger.info(f"   [{i}/{len(team_urls)}] {url[-40:]}...")
            
            soup = scrape_page_selenium(url, driver)
            
            if not soup:
                logger.info(f"      ○ Kein Content")
                continue
            
            try:
                employees = extract_employees_from_page(soup)
                
                if employees:
                    all_employees.extend(employees)
                    logger.info(f"      ✅ {len(employees)} MA gefunden")
                else:
                    logger.info(f"      ○ Keine MA")
            except Exception as e:
                logger.error(f"      ❌ Fehler: {e}")
    finally:
        driver.quit()
        logger.debug("  Selenium driver geschlossen")
    
    # Dedupliziere
    seen_names = set()
    unique_employees = []
    for emp in all_employees:
        name_key = emp['name'].lower()
        if name_key not in seen_names:
            seen_names.add(name_key)
            unique_employees.append(emp)
        else:
            logger.debug(f"  Duplikat entfernt: {emp['name']}")
    
    logger.info(f"📊 Total: {len(unique_employees)} MA")
    
    return {
        **state,
        "ansprechpartner": unique_employees,
        "needs_manual_work": len(unique_employees) == 0
    }

def data_formatter(state: AgentState) -> AgentState:
    logger.info("📝 data_formatter() started")
    employees = state["ansprechpartner"]
    autohaus = state["autohauseintrag"]
    needs_manual = state.get("needs_manual_work", False)
    
    status = "🔴 MANUELL" if needs_manual else "✅ OK"
    logger.debug(f"  Status: {status}")
    
    # ✨ NEU: Erstelle eine Zeile PRO Mitarbeiter
    result_entries = []
    
    if employees:
        # Für jeden Mitarbeiter eine Zeile
        for emp in employees:
            entry = {
                "Nr": autohaus.get("Nr", ""),
                "Kundennummer": autohaus.get("Kundennummer", ""),
                "Kurzbezeichnung": autohaus["Name"],
                "Firma": autohaus.get("Firma", ""),
                "Ort": autohaus.get("Ort", ""),
                "Website": state["website"],
                "Hersteller": "MAZDA",
                "Status": status,
                # Mitarbeiter-Daten
                "Mitarbeiter_Name": emp.get("name", ""),
                "Mitarbeiter_Position": emp.get("position", ""),
                "Mitarbeiter_Email": emp.get("email", ""),
                "Mitarbeiter_Telefon": emp.get("telefon", ""),
                "Mitarbeiter_Mobil": emp.get("mobil", "")
            }
            result_entries.append(entry)
    else:
        # Keine Mitarbeiter gefunden - eine Zeile ohne MA-Daten
        entry = {
            "Nr": autohaus.get("Nr", ""),
            "Kundennummer": autohaus.get("Kundennummer", ""),
            "Kurzbezeichnung": autohaus["Name"],
            "Firma": autohaus.get("Firma", ""),
            "Ort": autohaus.get("Ort", ""),
            "Website": state["website"],
            "Hersteller": "MAZDA",
            "Status": status,
            # Leere Mitarbeiter-Daten
            "Mitarbeiter_Name": "",
            "Mitarbeiter_Position": "",
            "Mitarbeiter_Email": "",
            "Mitarbeiter_Telefon": "",
            "Mitarbeiter_Mobil": ""
        }
        result_entries.append(entry)
    
    return {**state, "result_entry": result_entries}

# ============== GRAPH ==============

def create_graph():
    graph = StateGraph(AgentState)
    
    graph.add_node("url_finder", url_finder)
    graph.add_node("team_page_finder", team_page_finder)
    graph.add_node("employee_scraper", employee_scraper)
    graph.add_node("data_formatter", data_formatter)
    
    graph.set_entry_point("url_finder")
    graph.add_edge("url_finder", "team_page_finder")
    graph.add_edge("team_page_finder", "employee_scraper")
    graph.add_edge("employee_scraper", "data_formatter")
    graph.add_edge("data_formatter", END)
    
    return graph.compile()

# ============== MAIN ==============

if __name__ == "__main__":
    logger.info("="*70)
    logger.info("🏭 MAZDA AGENT - FINAL (Direkt zur Team-Seite)")
    logger.info("="*70)
    logger.info("⚡ Nur /ueber-uns/autohaus/unser-team/ - ohne Assistenz")
    logger.info(f"📝 Log: {log_filename}")
    logger.info("")
    
    # Selenium Check
    try:
        driver = setup_selenium_driver()
        driver.quit()
        logger.info("✅ Selenium bereit\n")
    except Exception as e:
        logger.error(f"❌ Selenium-Fehler: {e}\n")
        exit(1)
    
    # Lade Daten
    df = pd.read_excel("autohauser.xlsx")
    total = len(df)
    logger.info(f"📊 {total} Einträge geladen\n")
    
    app = create_graph()
    results = []
    start_time = time.time()
    
    for index, row in df.iterrows():
        autohaus_name = str(row.get('Kurzbezeichnung', '')).strip()
        
        if not autohaus_name or autohaus_name in ["nan", "NaN", ""]:
            continue
        
        logger.info("")
        logger.info("="*70)
        logger.info(f"[{index+1}/{total}] {autohaus_name}")
        logger.info("="*70)
        
        initial_state = {
            "autohauseintrag": {
                "Nr": str(row.get('Nr', '')).strip(),
                "Kundennummer": str(row.get('Kundennummer', '')).strip(),
                "Name": autohaus_name,
                "Firma": str(row.get('Firma', '')).strip(),
                "Ort": str(row.get('Ort', '')).strip(),
                "Web": str(row.get('Web', '')).strip()
            },
            "website": "",
            "team_pages": [],
            "ansprechpartner": [],
            "result_entry": {},
            "needs_manual_work": False
        }
        
        try:
            final_state = app.invoke(initial_state)
            if final_state.get("result_entry"):
                # ✨ NEU: result_entry ist jetzt eine Liste
                result_entries = final_state["result_entry"]
                if isinstance(result_entries, list):
                    results.extend(result_entries)  # Füge alle hinzu
                else:
                    results.append(result_entries)  # Fallback (alte Version)
        except Exception as e:
            logger.error(f"❌ Fehler: {e}")
    
    elapsed = time.time() - start_time
    
    logger.info("")
    logger.info("="*70)
    logger.info("💾 Speichere Ergebnisse...")
    
    # Sortiere
    results_success = [r for r in results if "✅" in r.get("Status", "")]
    results_failed = [r for r in results if "🔴" in r.get("Status", "")]
    
    # ✨ Timestamp für eindeutige Dateinamen (Excel kann offen bleiben!)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Export
    if results_success:
        filename = f"mazda_erfolg_{timestamp}.xlsx"
        pd.DataFrame(results_success).to_excel(filename, index=False)
        logger.info(f"✅ {filename} ({len(results_success)} Einträge)")
    
    if results_failed:
        filename = f"mazda_manuell_{timestamp}.xlsx"
        pd.DataFrame(results_failed).to_excel(filename, index=False)
        logger.info(f"🔴 {filename} ({len(results_failed)} Einträge)")
    
    filename = f"mazda_gesamt_{timestamp}.xlsx"
    pd.DataFrame(results).to_excel(filename, index=False)
    logger.info(f"📊 {filename} ({len(results)} Einträge)")
    
    # Statistik
    results_success_rows = [r for r in results if "✅" in r.get("Status", "")]
    results_failed_rows = [r for r in results if "🔴" in r.get("Status", "")]
    
    # Zähle einzigartige Autohäuser
    unique_success = len(set(r.get("Kurzbezeichnung", "") for r in results_success_rows))
    unique_failed = len(set(r.get("Kurzbezeichnung", "") for r in results_failed_rows))
    
    total_employees = len(results_success_rows)  # Jede Zeile = 1 Mitarbeiter
    
    logger.info("")
    logger.info("="*70)
    logger.info("📊 STATISTIK")
    logger.info("="*70)
    logger.info(f"⏱️  Zeit: {elapsed/60:.1f} Min")
    logger.info(f"✅ Erfolgreiche Autohäuser: {unique_success}")
    logger.info(f"🔴 Manuelle Autohäuser: {unique_failed}")
    logger.info(f"👥 Mitarbeiter gesamt: {total_employees}")
    logger.info(f"📊 Durchschnitt: {total_employees/max(unique_success,1):.1f} MA pro Autohaus")
    logger.info(f"🎯 Quote: {unique_success/(unique_success+unique_failed)*100:.1f}%")
    logger.info("="*70)
    logger.info("")
    logger.info(f"📝 Detailliertes Log: {log_filename}")
