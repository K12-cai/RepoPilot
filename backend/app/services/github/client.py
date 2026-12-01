import asyncio
from typing import Any

import httpx

from app.core.config import settings


class GitHubClient:
    def __init__(self, token: str | None = None, base_url: str | None = None) -> None:
        self.token = settings.github_token if token is None else token
        self.base_url = (base_url or settings.github_api_base_url).rstrip("/")

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    async def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        return (await self._get(path, params, timeout=30)).json()

    async def get_bytes(self, path: str, params: dict[str, Any] | None = None) -> bytes:
        return (await self._get(path, params, timeout=60)).content

    async def _get(self, path: str, params: dict[str, Any] | None, *, timeout: int) -> httpx.Response:
        proxy = settings.github_proxy_url if self.base_url == "https://api.github.com" else None
        for attempt, route in enumerate((proxy, None)):
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, proxy=route) as client:
                try:
                    response = await client.get(f"{self.base_url}{path}", headers=self._headers(), params=params)
                    response.raise_for_status()
                    return response
                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ProxyError):
                    if attempt == 1:
                        raise
                    await asyncio.sleep(0.3)

    async def post(self, path: str, payload: dict[str, Any]) -> Any:
        async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
            response = await client.post(f"{self.base_url}{path}", headers=self._headers(), json=payload)
            response.raise_for_status()
            return response.json()

    async def patch(self, path: str, payload: dict[str, Any]) -> Any:
        async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
            response = await client.patch(f"{self.base_url}{path}", headers=self._headers(), json=payload)
            response.raise_for_status()
            return response.json()

    async def get_repo(self, owner: str, repo: str) -> dict[str, Any]:
        return await self.get(f"/repos/{owner}/{repo}")

    async def create_issue_comment(self, owner: str, repo: str, issue_number: int, body: str) -> dict[str, Any]:
        return await self.post(f"/repos/{owner}/{repo}/issues/{issue_number}/comments", {"body": body})

    async def create_issue(self, owner: str, repo: str, title: str, body: str) -> dict[str, Any]:
        return await self.post(f"/repos/{owner}/{repo}/issues", {"title": title, "body": body})

    async def close_issue(self, owner: str, repo: str, issue_number: int) -> dict[str, Any]:
        return await self.patch(f"/repos/{owner}/{repo}/issues/{issue_number}", {"state": "closed"})

    async def add_issue_labels(self, owner: str, repo: str, issue_number: int, labels: list[str]) -> dict[str, Any]:
        return await self.post(f"/repos/{owner}/{repo}/issues/{issue_number}/labels", {"labels": labels})
