# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Query Factory methods to support CLI and API.

This module provides factory functions for creating various search engines
based on configuration and data inputs.
"""

import logging
from typing import Optional, List, Dict

from graphrag_llm.completion import create_completion
from graphrag_llm.embedding import create_embedding
from graphrag_vectors import VectorStore

from graphrag.callbacks.query_callbacks import QueryCallbacks
from graphrag.config.models.graph_rag_config import GraphRagConfig
from graphrag.data_model.community import Community
from graphrag.data_model.community_report import CommunityReport
from graphrag.data_model.covariate import Covariate
from graphrag.data_model.entity import Entity
from graphrag.data_model.relationship import Relationship
from graphrag.data_model.text_unit import TextUnit
from graphrag.query.context_builder.entity_extraction import EntityVectorStoreKey
from graphrag.query.structured_search.basic_search.basic_context import (
    BasicSearchContext,
)
from graphrag.query.structured_search.basic_search.search import BasicSearch
from graphrag.query.structured_search.drift_search.drift_context import (
    DRIFTSearchContextBuilder,
)
from graphrag.query.structured_search.drift_search.search import DRIFTSearch
from graphrag.query.structured_search.global_search.community_context import (
    GlobalCommunityContext,
)
from graphrag.query.structured_search.global_search.search import GlobalSearch
from graphrag.query.structured_search.local_search.mixed_context import (
    LocalSearchMixedContext,
)
from graphrag.query.structured_search.local_search.search import LocalSearch

# Initialize logger
logger = logging.getLogger(__name__)


def get_local_search_engine(
    config: GraphRagConfig,
    reports: List[CommunityReport],
    text_units: List[TextUnit],
    entities: List[Entity],
    relationships: List[Relationship],
    covariates: Dict[str, List[Covariate]],
    response_type: str,
    description_embedding_store: VectorStore,
    system_prompt: Optional[str] = None,
    callbacks: Optional[List[QueryCallbacks]] = None,
) -> LocalSearch:
    """Create a local search engine based on data + configuration.

    Args:
        config: GraphRag configuration object.
        reports: List of community reports.
        text_units: List of text units.
        entities: List of entities.
        relationships: List of relationships.
        covariates: Dictionary of covariate lists.
        response_type: Type of response to generate.
        description_embedding_store: Vector store for entity description embeddings.
        system_prompt: Optional system prompt override.
        callbacks: Optional list of query callbacks.

    Returns:
        LocalSearch: Configured local search engine instance.

    Raises:
        ValueError: If required configuration is missing.
    """
    logger.debug("Creating local search engine")

    if not config.local_search:
        raise ValueError("Local search configuration is required")

    model_settings = config.get_completion_model_config(
        config.local_search.completion_model_id
    )

    chat_model = create_completion(model_settings)
    embedding_settings = config.get_embedding_model_config(
        config.local_search.embedding_model_id
    )
    embedding_model = create_embedding(embedding_settings)
    tokenizer = chat_model.tokenizer
    ls_config = config.local_search
    model_params = model_settings.call_args

    logger.debug(f"Local search engine created with {len(entities)} entities")

    return LocalSearch(
        model=chat_model,
        system_prompt=system_prompt,
        context_builder=LocalSearchMixedContext(
            community_reports=reports,
            text_units=text_units,
            entities=entities,
            relationships=relationships,
            covariates=covariates,
            entity_text_embeddings=description_embedding_store,
            embedding_vectorstore_key=EntityVectorStoreKey.ID,
            text_embedder=embedding_model,
            tokenizer=tokenizer,
        ),
        tokenizer=tokenizer,
        model_params=model_params,
        context_builder_params={
            "text_unit_prop": ls_config.text_unit_prop,
            "community_prop": ls_config.community_prop,
            "conversation_history_max_turns": ls_config.conversation_history_max_turns,
            "conversation_history_user_turns_only": True,
            "top_k_mapped_entities": ls_config.top_k_entities,
            "top_k_relationships": ls_config.top_k_relationships,
            "include_entity_rank": True,
            "include_relationship_weight": True,
            "include_community_rank": False,
            "return_candidate_context": False,
            "embedding_vectorstore_key": EntityVectorStoreKey.ID,
            "max_context_tokens": ls_config.max_context_tokens,
        },
        response_type=response_type,
        callbacks=callbacks,
    )


def get_global_search_engine(
    config: GraphRagConfig,
    reports: List[CommunityReport],
    entities: List[Entity],
    communities: List[Community],
    response_type: str,
    dynamic_community_selection: bool = False,
    map_system_prompt: Optional[str] = None,
    reduce_system_prompt: Optional[str] = None,
    general_knowledge_inclusion_prompt: Optional[str] = None,
    callbacks: Optional[List[QueryCallbacks]] = None,
) -> GlobalSearch:
    """Create a global search engine based on data + configuration.

    Args:
        config: GraphRag configuration object.
        reports: List of community reports.
        entities: List of entities.
        communities: List of communities.
        response_type: Type of response to generate.
        dynamic_community_selection: Enable dynamic community selection.
        map_system_prompt: Optional map system prompt override.
        reduce_system_prompt: Optional reduce system prompt override.
        general_knowledge_inclusion_prompt: Optional knowledge prompt override.
        callbacks: Optional list of query callbacks.

    Returns:
        GlobalSearch: Configured global search engine instance.

    Raises:
        ValueError: If required configuration is missing.
    """
    logger.debug("Creating global search engine")

    if not config.global_search:
        raise ValueError("Global search configuration is required")

    model_settings = config.get_completion_model_config(
        config.global_search.completion_model_id
    )

    model = create_completion(model_settings)
    model_params = model_settings.call_args
    tokenizer = model.tokenizer
    gs_config = config.global_search

    dynamic_community_selection_kwargs: Dict[str, object] = {}
    if dynamic_community_selection:
        logger.debug("Enabling dynamic community selection")
        dynamic_community_selection_kwargs.update({
            "model": model,
            "tokenizer": tokenizer,
            "keep_parent": gs_config.dynamic_search_keep_parent,
            "num_repeats": gs_config.dynamic_search_num_repeats,
            "use_summary": gs_config.dynamic_search_use_summary,
            "concurrent_coroutines": config.concurrent_requests,
            "threshold": gs_config.dynamic_search_threshold,
            "max_level": gs_config.dynamic_search_max_level,
            "model_params": {**model_params},
        })

    logger.debug(f"Global search engine created with {len(reports)} reports")

    return GlobalSearch(
        model=model,
        map_system_prompt=map_system_prompt,
        reduce_system_prompt=reduce_system_prompt,
        general_knowledge_inclusion_prompt=general_knowledge_inclusion_prompt,
        context_builder=GlobalCommunityContext(
            community_reports=reports,
            communities=communities,
            entities=entities,
            tokenizer=tokenizer,
            dynamic_community_selection=dynamic_community_selection,
            dynamic_community_selection_kwargs=dynamic_community_selection_kwargs,
        ),
        tokenizer=tokenizer,
        max_data_tokens=gs_config.data_max_tokens,
        map_llm_params={**model_params},
        reduce_llm_params={**model_params},
        map_max_length=gs_config.map_max_length,
        reduce_max_length=gs_config.reduce_max_length,
        allow_general_knowledge=False,
        json_mode=False,
        context_builder_params={
            "use_community_summary": False,
            "shuffle_data": True,
            "include_community_rank": True,
            "min_community_rank": 0,
            "community_rank_name": "rank",
            "include_community_weight": True,
            "community_weight_name": "occurrence weight",
            "normalize_community_weight": True,
            "max_context_tokens": gs_config.max_context_tokens,
            "context_name": "Reports",
        },
        concurrent_coroutines=config.concurrent_requests,
        response_type=response_type,
        callbacks=callbacks,
    )


def get_drift_search_engine(
    config: GraphRagConfig,
    reports: List[CommunityReport],
    text_units: List[TextUnit],
    entities: List[Entity],
    relationships: List[Relationship],
    description_embedding_store: VectorStore,
    response_type: str,
    local_system_prompt: Optional[str] = None,
    reduce_system_prompt: Optional[str] = None,
    callbacks: Optional[List[QueryCallbacks]] = None,
) -> DRIFTSearch:
    """Create a DRIFT search engine based on data + configuration.

    Args:
        config: GraphRag configuration object.
        reports: List of community reports.
        text_units: List of text units.
        entities: List of entities.
        relationships: List of relationships.
        description_embedding_store: Vector store for entity description embeddings.
        response_type: Type of response to generate.
        local_system_prompt: Optional local system prompt override.
        reduce_system_prompt: Optional reduce system prompt override.
        callbacks: Optional list of query callbacks.

    Returns:
        DRIFTSearch: Configured DRIFT search engine instance.

    Raises:
        ValueError: If required configuration is missing.
    """
    logger.debug("Creating DRIFT search engine")

    if not config.drift_search:
        raise ValueError("DRIFT search configuration is required")

    chat_model_settings = config.get_completion_model_config(
        config.drift_search.completion_model_id
    )

    chat_model = create_completion(chat_model_settings)
    embedding_model_settings = config.get_embedding_model_config(
        config.drift_search.embedding_model_id
    )
    embedding_model = create_embedding(embedding_model_settings)
    tokenizer = chat_model.tokenizer

    logger.debug(f"DRIFT search engine created with {len(text_units)} text units")

    return DRIFTSearch(
        model=chat_model,
        context_builder=DRIFTSearchContextBuilder(
            model=chat_model,
            text_embedder=embedding_model,
            entities=entities,
            relationships=relationships,
            reports=reports,
            entity_text_embeddings=description_embedding_store,
            text_units=text_units,
            local_system_prompt=local_system_prompt,
            reduce_system_prompt=reduce_system_prompt,
            config=config.drift_search,
            response_type=response_type,
        ),
        tokenizer=tokenizer,
        callbacks=callbacks,
    )


def get_basic_search_engine(
    text_units: List[TextUnit],
    text_unit_embeddings: VectorStore,
    config: GraphRagConfig,
    response_type: str,
    system_prompt: Optional[str] = None,
    callbacks: Optional[List[QueryCallbacks]] = None,
) -> BasicSearch:
    """Create a basic search engine based on data + configuration.

    Args:
        text_units: List of text units.
        text_unit_embeddings: Vector store for text unit embeddings.
        config: GraphRag configuration object.
        response_type: Type of response to generate.
        system_prompt: Optional system prompt override.
        callbacks: Optional list of query callbacks.

    Returns:
        BasicSearch: Configured basic search engine instance.

    Raises:
        ValueError: If required configuration is missing.
    """
    logger.debug("Creating basic search engine")

    if not config.basic_search:
        raise ValueError("Basic search configuration is required")

    chat_model_settings = config.get_completion_model_config(
        config.basic_search.completion_model_id
    )

    chat_model = create_completion(chat_model_settings)
    embedding_model_settings = config.get_embedding_model_config(
        config.basic_search.embedding_model_id
    )
    embedding_model = create_embedding(embedding_model_settings)
    tokenizer = chat_model.tokenizer
    bs_config = config.basic_search
    model_params = chat_model_settings.call_args

    logger.debug(f"Basic search engine created with {len(text_units)} text units")

    return BasicSearch(
        model=chat_model,
        system_prompt=system_prompt,
        response_type=response_type,
        context_builder=BasicSearchContext(
            text_embedder=embedding_model,
            text_unit_embeddings=text_unit_embeddings,
            text_units=text_units,
            tokenizer=tokenizer,
        ),
        tokenizer=tokenizer,
        model_params=model_params,
        context_builder_params={
            "embedding_vectorstore_key": "id",
            "k": bs_config.k,
            "max_context_tokens": bs_config.max_context_tokens,
        },
        callbacks=callbacks,
    )