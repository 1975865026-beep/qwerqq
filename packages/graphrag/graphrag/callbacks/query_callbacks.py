# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Query Callbacks.

This module provides callback interfaces and implementations for query execution events.
Callbacks allow monitoring and customization of the query pipeline execution.
"""

import logging
from typing import Any, Optional, List

from graphrag.callbacks.llm_callbacks import BaseLLMCallback
from graphrag.query.structured_search.base import SearchResult

# Initialize logger
logger = logging.getLogger(__name__)


class QueryCallbacks(BaseLLMCallback):
    """Callbacks used during query execution.

    This class defines the callback interface for query operations.
    Subclasses can override these methods to implement custom behavior
    for various query events.
    """

    def on_context(self, context: Any) -> None:
        """Handle when context data is constructed.

        Args:
            context: The context data that was constructed.
        """

    def on_map_response_start(self, map_response_contexts: List[str]) -> None:
        """Handle the start of map operation.

        Args:
            map_response_contexts: List of contexts for map operations.
        """

    def on_map_response_end(self, map_response_outputs: List[SearchResult]) -> None:
        """Handle the end of map operation.

        Args:
            map_response_outputs: List of search results from map operations.
        """

    def on_reduce_response_start(
        self, reduce_response_context: str | dict[str, Any]
    ) -> None:
        """Handle the start of reduce operation.

        Args:
            reduce_response_context: Context for the reduce operation.
        """

    def on_reduce_response_end(self, reduce_response_output: str) -> None:
        """Handle the end of reduce operation.

        Args:
            reduce_response_output: Output from the reduce operation.
        """

    def on_llm_new_token(self, token: Any) -> None:
        """Handle when a new token is generated.

        Args:
            token: The newly generated token.
        """

    def on_search_start(self, query: str, search_type: str) -> None:
        """Handle when a search operation starts.

        Args:
            query: The user query being executed.
            search_type: Type of search (e.g., 'local', 'global', 'drift', 'basic').
        """

    def on_search_end(self, query: str, search_type: str, duration: float) -> None:
        """Handle when a search operation ends.

        Args:
            query: The user query that was executed.
            search_type: Type of search that was performed.
            duration: Time taken for the search in seconds.
        """

    def on_error(self, error: Exception, query: Optional[str] = None) -> None:
        """Handle when an error occurs during query execution.

        Args:
            error: The exception that occurred.
            query: The query being processed when the error occurred.
        """


class LoggingQueryCallbacks(QueryCallbacks):
    """Query callbacks that log events.

    This implementation logs various query events at appropriate log levels.
    Useful for monitoring and debugging query execution.
    """

    def on_context(self, context: Any) -> None:
        """Log context construction event."""
        logger.debug("Context data constructed")

    def on_map_response_start(self, map_response_contexts: List[str]) -> None:
        """Log map operation start."""
        logger.debug(f"Starting map operation with {len(map_response_contexts)} contexts")

    def on_map_response_end(self, map_response_outputs: List[SearchResult]) -> None:
        """Log map operation completion."""
        logger.debug(f"Map operation completed with {len(map_response_outputs)} results")

    def on_reduce_response_start(
        self, reduce_response_context: str | dict[str, Any]
    ) -> None:
        """Log reduce operation start."""
        logger.debug("Starting reduce operation")

    def on_reduce_response_end(self, reduce_response_output: str) -> None:
        """Log reduce operation completion."""
        logger.debug(f"Reduce operation completed, response length: {len(reduce_response_output)}")

    def on_llm_new_token(self, token: Any) -> None:
        """Log new token generation."""
        logger.debug(f"New token generated: {token}")

    def on_search_start(self, query: str, search_type: str) -> None:
        """Log search start."""
        logger.info(f"Starting {search_type} search for query: {query[:100]}...")

    def on_search_end(self, query: str, search_type: str, duration: float) -> None:
        """Log search completion."""
        logger.info(f"{search_type} search completed in {duration:.2f}s")

    def on_error(self, error: Exception, query: Optional[str] = None) -> None:
        """Log error occurrence."""
        query_info = f" for query: {query[:50]}..." if query else ""
        logger.error(f"Error occurred{query_info}: {str(error)}", exc_info=True)