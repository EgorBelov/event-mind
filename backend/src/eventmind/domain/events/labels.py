"""Общие русские подписи для людей. Коды каталога и поиска остаются прежними."""
import re

from eventmind.domain.events.taxonomy import canonicalize_city, city_label, slugify_code

FORMATS = {"online": "Онлайн", "offline": "Очно", "hybrid": "Очно и онлайн"}
LEVELS = {
    "beginner": "Для начинающих", "junior": "Для начинающих",
    "middle": "Для специалистов с опытом", "advanced": "Для опытных специалистов",
    "senior": "Для опытных специалистов",
}
TYPES = {
    "meetup": "Встреча", "webinar": "Вебинар", "workshop": "Практикум",
    "conference": "Конференция", "hackathon": "Хакатон", "lecture": "Лекция",
}
_TOPICS = {
    "ai_ml": "Искусственный интеллект и машинное обучение",
    "ml": "Машинное обучение", "ai": "Искусственный интеллект",
    "data_science": "Анализ данных", "business_analytics": "Бизнес-аналитика",
    "backend": "Серверная разработка", "frontend": "Разработка интерфейсов",
    "product": "Управление продуктом", "cybersecurity": "Кибербезопасность",
    "devops": "Разработка и эксплуатация", "mobile": "Мобильная разработка",
    "data_engineering": "Инженерия данных", "data_analysis": "Анализ данных",
    "data_analytics": "Аналитика данных", "data_scientist": "Специалист по анализу данных",
    "backend-разработчик": "Разработчик серверной части",
    "frontend-разработчик": "Разработчик интерфейсов",
    "product_manager": "Менеджер продукта", "data_engineer": "Инженер данных",
    "fullstack": "Разработка серверной части и интерфейсов",
    "mlops": "Внедрение моделей машинного обучения", "sre": "Надёжность сервисов",
    "cloud_computing": "Облачные вычисления", "web_development": "Веб-разработка",
    "deep_learning": "Глубокое обучение", "big_data": "Большие данные",
    "backend_developer": "Разработчик серверной части",
    "frontend_developer": "Разработчик интерфейсов", "developer": "Разработчик",
    "software_engineer": "Инженер-программист", "qa": "Тестирование",
    "testing": "Тестирование", "cloud": "Облачные технологии",
    "highload": "Высоконагруженные системы", "databases": "Базы данных",
    "llm": "Большие языковые модели", "nlp": "Обработка естественного языка",
    "machine_learning": "Машинное обучение", "computer_vision": "Компьютерное зрение",
    "architecture": "Архитектура программ", "security": "Безопасность",
    "golang": "Go", "go": "Go", "javascript": "JavaScript", "typescript": "TypeScript",
    "postgresql": "PostgreSQL", "sql": "SQL", "fastapi": "FastAPI", "k8s": "Kubernetes",
    "nodejs": "Node.js", "c++": "C++", "c#": "C#", "ios": "iOS",
}
_INTERNAL = re.compile(
    r"\b(?:event_id|user_id|feed_id|skill_gap[s]?|quality_score|hype_score|"
    r"mmr_lambda|cosine_similarity|thompson_sampling|reco_strategy)\b"
    r"|\b(?:score|cosine|bayesian|MMR|ID)\s*[:=#]\s*[\d.-]+"
    r"|\$?\{\{?\s*[a-z_]\w*(?:\.\w+)*\s*\}\}?", re.I
)


def public_text(value: str, fallback: str = "") -> str:
    """Не выдаём служебную подстановку за текст или дословную цитату."""
    return fallback if _INTERNAL.search(value) else value


_OTHER_CITIES = {"omsk": "Омск", "barnaul": "Барнаул", "irkutsk": "Иркутск", "minsk": "Минск"}


def search_city(value: str | None) -> str:
    code = canonicalize_city(value)
    return next((k for k, v in _OTHER_CITIES.items() if slugify_code(v) == code), code)


def city_variants(code: str) -> set[str]:
    canonical = search_city(code)
    return {canonical, slugify_code(place(canonical))} - {""}


def place(code: str | None) -> str:
    if not code or code in {"any", "unknown"}:
        return ""
    return _OTHER_CITIES.get(code, city_label(code))


def topic(code: str) -> str:
    key = slugify_code(code)
    if not key or key in {"any", "unknown"} or not public_text(code):
        return ""
    if key in _TOPICS:
        return _TOPICS[key]
    if "_" in code and code.isascii():
        return "Другая тема"
    # Сохраняем регистр названий технологий, например Next.js.
    name = code.replace("_", " ").strip()
    return name[:1].upper() + name[1:]


def skill_code(value: str) -> str:
    """Понимаем и русские названия из интерфейса, и названия технологий."""
    key = slugify_code(value)
    return _SKILL_NAMES.get(slugify_code(_TOPICS.get(key, key)), key)


_SKILL_NAMES = {slugify_code(name): code for code, name in _TOPICS.items()}
_SKILL_NAMES.update({"kubernetes": "kubernetes", "go": "go", "анализ_данных": "data_science"})


def skill_name(code: str) -> str:
    """Для неизвестного кода можно объяснить совпадение без показа кода."""
    if code in _TOPICS:
        return _TOPICS[code]
    if code in {"python", "kubernetes", "docker", "kafka", "airflow", "rust", "java", "redis"}:
        return code.capitalize()
    return ""


def equivalent_codes(values: tuple[str, ...]) -> set[str]:
    """Равнозначные коды тем и подписи из уже существующего каталога."""
    blocked = {skill_code(v) for v in values} - {""}
    return blocked | {
        slugify_code(alias)
        for code, name in _TOPICS.items() if skill_code(code) in blocked
        for alias in (code, name)
    }
