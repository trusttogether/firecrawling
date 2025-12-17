
import asyncio
import json
from firecrawl import AsyncFirecrawlApp, ScrapeOptions
from datetime import datetime

# Custom encoder to handle datetime objects
class EnhancedJSONEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, datetime):
            return o.isoformat()
        return super().default(o)

async def main():
    app = AsyncFirecrawlApp(api_key='fc-e4019139d9ce482bb1861f15dd13dc0b')

    response = await app.crawl_url(
        url="http://lazybuguru.lt/",
        limit=25,
        scrape_options=ScrapeOptions(
            formats=["markdown"],
            onlyMainContent=True
        )
    )

    # Convert to dict using model_dump (Pydantic v2+)
    response_dict = response.model_dump()

    # Write to file using custom JSON encoder
    with open("nested_output.json", "w", encoding="utf-8") as f:
        json.dump(response_dict, f, ensure_ascii=False, indent=2, cls=EnhancedJSONEncoder)

asyncio.run(main())
