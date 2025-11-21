import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Predictor de Pokémon Legendarios", 
    layout="wide"
)
st.title("Predictor de Pokémon Legendarios")

MODEL_PATHS = {
    'K-Nearest Neighbors': 'modelo_knn.pkl',
    'Naive Bayes': 'modelo_naive_bayes.pkl', 
    'Decision Tree': 'modelo_decision_tree.pkl'
}

def cargar_modelos():
    modelos = {}
    
    for nombre, path in MODEL_PATHS.items():
        if os.path.exists(path):
            try:
                modelos[nombre] = joblib.load(path)
                st.sidebar.success(f"{nombre} cargado")
            except Exception as e:
                st.sidebar.error(f"Error cargando {nombre}: {e}")
        else:
            st.sidebar.error(f"Archivo no encontrado: {path}")
    
    return modelos

def cargar_datos_pokemon():
    try:
        df = pd.read_csv('pokemon.csv')
        df = df.drop(index=773, errors='ignore')
        
        columnas_numericas = ['base_total', 'attack', 'capture_rate', 'sp_attack', 'sp_defense', 'percentage_male']
        
        for columna in columnas_numericas:
            if columna in df.columns:
                df[columna] = pd.to_numeric(df[columna], errors='coerce')
                if not df[columna].isna().all():
                    df[columna] = df[columna].fillna(df[columna].median())
        
        df['height_m'] = pd.to_numeric(df['height_m'], errors='coerce').fillna(df['height_m'].median())
        df['weight_kg'] = pd.to_numeric(df['weight_kg'], errors='coerce').fillna(df['weight_kg'].median())
        df['type2'] = df['type2'].fillna("None")
        
        return df
        
    except FileNotFoundError:
        st.error("No se encontró el archivo pokemon.csv")
        return None
    except Exception as e:
        st.error(f"Error procesando el dataset: {e}")
        return None

st.sidebar.header("Configuración de Modelos")

modelos = cargar_modelos()
df_pokemon = cargar_datos_pokemon()

if not modelos:
    st.error("No se pudieron cargar los modelos. Verifica que los archivos .pkl estén en el directorio.")
    st.stop()

if df_pokemon is None:
    st.error("No se pudo cargar el dataset de Pokémon.")
    st.stop()

st.sidebar.header("Navegación")
seccion = st.sidebar.radio(
    "Selecciona una sección:",
    ["Predicción de Legendarios", "Búsqueda de Pokémon", "Análisis Exploratorio"]
)

if seccion == "Predicción de Legendarios":
    
    st.header("Predicción de Pokémon Legendarios")
    
    st.write("""
    Esta aplicación predice si un Pokémon es legendario usando tres modelos de Machine Learning entrenados con las siguientes características:
    - base_total: Poder total base
    - attack: Ataque
    - capture_rate: Tasa de captura  
    - sp_attack: Ataque especial
    - sp_defense: Defensa especial
    - percentage_male: Porcentaje masculino

    Selecciona un Pokémon de la lista y el modelo predecirá si es legendario o no.
    """)

    st.sidebar.header("Configurar Predicción")

    modelo_seleccionado = st.sidebar.selectbox(
        "Seleccionar Modelo:",
        list(modelos.keys())
    )

    modelo = modelos[modelo_seleccionado]
    st.sidebar.info(f"Modelo: {type(modelo).__name__}")

    st.sidebar.header("Seleccionar Pokémon")

    filtro_legendario = st.sidebar.selectbox(
        "Filtrar por tipo:",
        ["Todos", "Solo Legendarios", "Solo No Legendarios"]
    )

    if filtro_legendario == "Solo Legendarios":
        df_filtrado = df_pokemon[df_pokemon['is_legendary'] == 1]
    elif filtro_legendario == "Solo No Legendarios":
        df_filtrado = df_pokemon[df_pokemon['is_legendary'] == 0]
    else:
        df_filtrado = df_pokemon

    def formatear_nombre_pokemon(row):
        legendary_indicator = " (Legendario)" if row['is_legendary'] == 1 else ""
        return f"{row['name']} ({row['type1']}{'/' + row['type2'] if pd.notna(row['type2']) and row['type2'] != 'None' else ''}){legendary_indicator}"

    pokemon_lista = df_filtrado.apply(formatear_nombre_pokemon, axis=1).tolist()

    if len(pokemon_lista) > 0:
        pokemon_seleccionado_nombre = st.sidebar.selectbox(
            "Selecciona un Pokémon:",
            pokemon_lista,
            index=0
        )

        pokemon_nombre_real = pokemon_seleccionado_nombre.split(' (')[0]
        pokemon_seleccionado = df_pokemon[df_pokemon['name'] == pokemon_nombre_real].iloc[0]

        features_orden = ['base_total', 'attack', 'capture_rate', 'sp_attack', 'sp_defense', 'percentage_male']
        nuevo_pokemon = np.array([[pokemon_seleccionado[feature] for feature in features_orden]])

        try:
            prediccion = modelo.predict(nuevo_pokemon)[0]
            
            if hasattr(modelo, 'predict_proba'):
                probabilidades = modelo.predict_proba(nuevo_pokemon)[0]
                confianza_legendario = probabilidades[1] * 100
                confianza_no_legendario = probabilidades[0] * 100
            else:
                confianza_legendario = 50.0
                confianza_no_legendario = 50.0
            
            st.header("Resultado de la Predicción")
            
            col1, col2, col3 = st.columns([1, 1, 1])
            
            with col1:
                st.subheader("Información del Pokémon")
                st.write(f"Nombre: {pokemon_seleccionado['name']}")
                st.write(f"Tipo 1: {pokemon_seleccionado['type1']}")
                st.write(f"Tipo 2: {pokemon_seleccionado['type2'] if pd.notna(pokemon_seleccionado['type2']) and pokemon_seleccionado['type2'] != 'None' else 'Ninguno'}")
                st.write(f"Generación: {pokemon_seleccionado['generation']}")
                st.write(f"Base Total: {pokemon_seleccionado['base_total']}")
            
            with col2:
                st.subheader("Predicción del Modelo")
                if prediccion == 1:
                    st.error("ES LEGENDARIO!")
                    st.balloons()
                else:
                    st.success("No es legendario")
                
                es_realmente_legendario = pokemon_seleccionado['is_legendary'] == 1
                if es_realmente_legendario:
                    st.info(f"Realmente es legendario: Sí")
                else:
                    st.info(f"Realmente es legendario: No")
                    
                prediccion_correcta = (prediccion == 1) == es_realmente_legendario
                if prediccion_correcta:
                    st.success("Predicción correcta")
                else:
                    st.error("Predicción incorrecta")
            
            with col3:
                st.subheader("Confianzas")
                st.metric(label="Confianza Legendario", value=f"{confianza_legendario:.1f}%")
                st.metric(label="Confianza No Legendario", value=f"{confianza_no_legendario:.1f}%")
                
                st.subheader("Características Usadas")
                for feature in features_orden:
                    st.write(f"- {feature}: {pokemon_seleccionado[feature]}")
            
            st.subheader("Probabilidades de Predicción")
            
            fig, ax = plt.subplots(figsize=(10, 3))
            categorias = ['No Legendario', 'Legendario']
            probabilidades_plot = [confianza_no_legendario, confianza_legendario]
            colores = ['#2E8B57', '#FF6347']
            
            bars = ax.barh(categorias, probabilidades_plot, color=colores, alpha=0.7)
            ax.set_xlim(0, 100)
            ax.set_xlabel('Probabilidad (%)')
            ax.set_title('Confianza del Modelo')
            
            for bar, prob in zip(bars, probabilidades_plot):
                width = bar.get_width()
                ax.text(width + 1, bar.get_y() + bar.get_height()/2, 
                        f'{prob:.1f}%', ha='left', va='center', fontweight='bold')
            
            st.pyplot(fig)
            
        except Exception as e:
            st.error(f"Error en la predicción: {e}")

        st.header("Análisis Comparativo")

        col1, col2, col3 = st.columns(3)

        with col1:
            legendarios_stats = df_pokemon[df_pokemon['is_legendary'] == 1][features_orden].mean()
            no_legendarios_stats = df_pokemon[df_pokemon['is_legendary'] == 0][features_orden].mean()
            
            st.subheader("Comparación de Estadísticas")
            st.write("Promedio Legendarios:")
            for feature in features_orden[:3]:
                st.write(f"- {feature}: {legendarios_stats[feature]:.1f}")
            
            st.write("Promedio No Legendarios:")
            for feature in features_orden[:3]:
                st.write(f"- {feature}: {no_legendarios_stats[feature]:.1f}")

        with col2:
            st.subheader("Pokémon Seleccionado vs Promedios")
            
            feature_comparar = st.selectbox(
                "Comparar característica:",
                features_orden
            )
            
            if feature_comparar:
                valor_pokemon = pokemon_seleccionado[feature_comparar]
                avg_legendario = legendarios_stats[feature_comparar]
                avg_no_legendario = no_legendarios_stats[feature_comparar]
                
                fig, ax = plt.subplots(figsize=(8, 4))
                categorias = ['No Legendarios', 'Legendarios', pokemon_seleccionado['name']]
                valores = [avg_no_legendario, avg_legendario, valor_pokemon]
                colores = ['lightblue', 'lightcoral', 'gold']
                
                bars = ax.bar(categorias, valores, color=colores, alpha=0.7)
                ax.set_ylabel(feature_comparar.replace('_', ' ').title())
                ax.set_title(f'Comparación de {feature_comparar}')
                
                for bar, valor in zip(bars, valores):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                            f'{valor:.1f}', ha='center', va='bottom')
                
                st.pyplot(fig)

        with col3:
            st.subheader("Información del Modelo")
            st.write(f"Modelo seleccionado: {modelo_seleccionado}")
            st.write(f"Tipo: {type(modelo).__name__}")
            
            st.subheader("Valores del Pokémon")
            for feature in features_orden:
                st.write(f"- {feature}: {pokemon_seleccionado[feature]}")

        st.header("Distribución de Pokémon en el Dataset")

        col1, col2 = st.columns([1, 4])

        with col1:
            eje_x = st.selectbox(
                "Eje X:",
                features_orden,
                index=0
            )
            eje_y = st.selectbox(
                "Eje Y:", 
                features_orden,
                index=1
            )

        with col2:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            no_legendarios = df_pokemon[df_pokemon['is_legendary'] == 0]
            ax.scatter(
                no_legendarios[eje_x], 
                no_legendarios[eje_y], 
                c='lightblue', 
                label='No Legendarios', 
                alpha=0.6,
                s=50
            )
            
            legendarios = df_pokemon[df_pokemon['is_legendary'] == 1]
            ax.scatter(
                legendarios[eje_x], 
                legendarios[eje_y], 
                c='red', 
                label='Legendarios', 
                alpha=0.8,
                s=80
            )
            
            ax.scatter(
                pokemon_seleccionado[eje_x], 
                pokemon_seleccionado[eje_y], 
                c='gold', 
                marker='*', 
                s=300, 
                label=pokemon_seleccionado['name'],
                edgecolors='black',
                linewidth=2
            )
            
            ax.set_xlabel(eje_x.replace('_', ' ').title())
            ax.set_ylabel(eje_y.replace('_', ' ').title())
            ax.set_title(f'Distribución de Pokémon: {eje_x} vs {eje_y}')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            st.pyplot(fig)

        st.header("Explicación de las Características")

        explicaciones = {
            'base_total': "Suma de todas las estadísticas base (HP, Ataque, Defensa, etc.). Los Pokémon legendarios suelen tener valores más altos.",
            'attack': "Poder de ataque físico. Los Pokémon legendarios tienden a tener ataques más poderosos.",
            'capture_rate': "Facilidad para capturar el Pokémon. Los legendarios suelen tener tasas de captura más bajas.",
            'sp_attack': "Poder de ataque especial. Important para Pokémon que usan movimientos especiales.",
            'sp_defense': "Defensa contra ataques especiales. Los legendarios suelen tener mejores defensas.",
            'percentage_male': "Porcentaje de probabilidad de que el Pokémon sea macho. Algunos legendarios son genderless o tienen ratios específicos."
        }

        for feature, explicacion in explicaciones.items():
            with st.expander(f"{feature.replace('_', ' ').title()}"):
                st.write(explicacion)
    else:
        st.warning("No hay Pokémon que coincidan con el filtro seleccionado.")

elif seccion == "Búsqueda de Pokémon":
    
    st.header("Búsqueda Avanzada de Pokémon")
    st.write("Busca Pokémon según múltiples criterios y filtra los resultados.")
    
    st.sidebar.header("Filtros de Búsqueda")
    
    nombre_filter = st.sidebar.text_input("Buscar por nombre:")
    
    tipos_disponibles = sorted(df_pokemon['type1'].unique())
    tipo_seleccionado = st.sidebar.selectbox(
        "Tipo Principal (Type1):",
        ["Todos"] + list(tipos_disponibles)
    )
    
    tipos_secundarios = sorted(df_pokemon['type2'].dropna().unique())
    tipo_secundario_seleccionado = st.sidebar.selectbox(
        "Tipo Secundario (Type2):",
        ["Todos"] + list(tipos_secundarios)
    )
    
    abilities_filter = st.sidebar.text_input("Buscar en habilidades:")
    
    filtro_legendario = st.sidebar.selectbox(
        "Es legendario?",
        ["Todos", "Si", "No"]
    )
    
    generaciones = sorted(df_pokemon['generation'].unique())
    generacion_seleccionada = st.sidebar.selectbox(
        "Generación:",
        ["Todas"] + [f"Generación {g}" for g in generaciones]
    )
    
    st.sidebar.subheader("Filtros Numéricos")
    
    min_base_total, max_base_total = st.sidebar.slider(
        "Rango de Base Total:",
        min_value=int(df_pokemon['base_total'].min()),
        max_value=int(df_pokemon['base_total'].max()),
        value=(int(df_pokemon['base_total'].min()), int(df_pokemon['base_total'].max()))
    )
    
    min_hp, max_hp = st.sidebar.slider(
        "Rango de HP:",
        min_value=int(df_pokemon['hp'].min()),
        max_value=int(df_pokemon['hp'].max()),
        value=(int(df_pokemon['hp'].min()), int(df_pokemon['hp'].max()))
    )
    
    min_attack, max_attack = st.sidebar.slider(
        "Rango de Ataque:",
        min_value=int(df_pokemon['attack'].min()),
        max_value=int(df_pokemon['attack'].max()),
        value=(int(df_pokemon['attack'].min()), int(df_pokemon['attack'].max()))
    )
    
    min_defense, max_defense = st.sidebar.slider(
        "Rango de Defensa:",
        min_value=int(df_pokemon['defense'].min()),
        max_value=int(df_pokemon['defense'].max()),
        value=(int(df_pokemon['defense'].min()), int(df_pokemon['defense'].max()))
    )
    
    min_sp_attack, max_sp_attack = st.sidebar.slider(
        "Rango de Ataque Especial:",
        min_value=int(df_pokemon['sp_attack'].min()),
        max_value=int(df_pokemon['sp_attack'].max()),
        value=(int(df_pokemon['sp_attack'].min()), int(df_pokemon['sp_attack'].max()))
    )
    
    min_sp_defense, max_sp_defense = st.sidebar.slider(
        "Rango de Defensa Especial:",
        min_value=int(df_pokemon['sp_defense'].min()),
        max_value=int(df_pokemon['sp_defense'].max()),
        value=(int(df_pokemon['sp_defense'].min()), int(df_pokemon['sp_defense'].max()))
    )
    
    min_speed, max_speed = st.sidebar.slider(
        "Rango de Velocidad:",
        min_value=int(df_pokemon['speed'].min()),
        max_value=int(df_pokemon['speed'].max()),
        value=(int(df_pokemon['speed'].min()), int(df_pokemon['speed'].max()))
    )
    
    min_captura, max_captura = st.sidebar.slider(
        "Rango de Ratio de Captura:",
        min_value=int(df_pokemon['capture_rate'].min()),
        max_value=int(df_pokemon['capture_rate'].max()),
        value=(int(df_pokemon['capture_rate'].min()), int(df_pokemon['capture_rate'].max()))
    )
    
    min_egg_steps, max_egg_steps = st.sidebar.slider(
        "Rango de Base Egg Steps:",
        min_value=int(df_pokemon['base_egg_steps'].min()),
        max_value=int(df_pokemon['base_egg_steps'].max()),
        value=(int(df_pokemon['base_egg_steps'].min()), int(df_pokemon['base_egg_steps'].max()))
    )
    
    st.sidebar.subheader("Resistencias (Against)")
    
    against_features = [col for col in df_pokemon.columns if col.startswith('against_')]
    
    against_filtros = {}
    for feature in against_features[:6]:
        min_val = float(df_pokemon[feature].min())
        max_val = float(df_pokemon[feature].max())
        default_val = (min_val, max_val)
        
        against_filtros[feature] = st.sidebar.slider(
            f"{feature.replace('against_', '').title()}:",
            min_value=min_val,
            max_value=max_val,
            value=default_val,
            step=0.1
        )
    
    df_filtrado = df_pokemon.copy()
    
    if nombre_filter:
        df_filtrado = df_filtrado[df_filtrado['name'].str.contains(nombre_filter, case=False, na=False)]
    
    if tipo_seleccionado != "Todos":
        df_filtrado = df_filtrado[df_filtrado['type1'] == tipo_seleccionado]
    
    if tipo_secundario_seleccionado != "Todos":
        df_filtrado = df_filtrado[df_filtrado['type2'] == tipo_secundario_seleccionado]
    
    if abilities_filter:
        df_filtrado = df_filtrado[df_filtrado['abilities'].str.contains(abilities_filter, case=False, na=False)]
    
    if filtro_legendario != "Todos":
        es_legendario = 1 if filtro_legendario == "Si" else 0
        df_filtrado = df_filtrado[df_filtrado['is_legendary'] == es_legendario]
    
    if generacion_seleccionada != "Todas":
        generacion_num = int(generacion_seleccionada.split()[-1])
        df_filtrado = df_filtrado[df_filtrado['generation'] == generacion_num]
    
    df_filtrado = df_filtrado[
        (df_filtrado['base_total'] >= min_base_total) & 
        (df_filtrado['base_total'] <= max_base_total) &
        (df_filtrado['hp'] >= min_hp) & 
        (df_filtrado['hp'] <= max_hp) &
        (df_filtrado['attack'] >= min_attack) & 
        (df_filtrado['attack'] <= max_attack) &
        (df_filtrado['defense'] >= min_defense) & 
        (df_filtrado['defense'] <= max_defense) &
        (df_filtrado['sp_attack'] >= min_sp_attack) & 
        (df_filtrado['sp_attack'] <= max_sp_attack) &
        (df_filtrado['sp_defense'] >= min_sp_defense) & 
        (df_filtrado['sp_defense'] <= max_sp_defense) &
        (df_filtrado['speed'] >= min_speed) & 
        (df_filtrado['speed'] <= max_speed) &
        (df_filtrado['capture_rate'] >= min_captura) & 
        (df_filtrado['capture_rate'] <= max_captura) &
        (df_filtrado['base_egg_steps'] >= min_egg_steps) & 
        (df_filtrado['base_egg_steps'] <= max_egg_steps)
    ]
    
    for feature, (min_val, max_val) in against_filtros.items():
        df_filtrado = df_filtrado[
            (df_filtrado[feature] >= min_val) & 
            (df_filtrado[feature] <= max_val)
        ]
    
    st.subheader(f"Resultados de la Búsqueda: {len(df_filtrado)} Pokémon encontrados")
    
    if len(df_filtrado) > 0:
        columnas_base = ['name', 'type1', 'type2', 'generation', 'is_legendary', 
                        'base_total', 'hp', 'attack', 'defense', 'sp_attack', 'sp_defense', 'speed',
                        'capture_rate', 'base_egg_steps']
        
        columnas_against = against_features[:3]
        columnas_mostrar = columnas_base + columnas_against
        
        st.dataframe(
            df_filtrado[columnas_mostrar].rename(columns={
                'name': 'Nombre',
                'type1': 'Tipo 1',
                'type2': 'Tipo 2', 
                'generation': 'Generación',
                'is_legendary': 'Legendario',
                'base_total': 'Base Total',
                'hp': 'HP',
                'attack': 'Ataque',
                'defense': 'Defensa',
                'sp_attack': 'Ataque Esp',
                'sp_defense': 'Defensa Esp',
                'speed': 'Velocidad',
                'capture_rate': 'Captura',
                'base_egg_steps': 'Huevos'
            }),
            use_container_width=True
        )
        
        col1, col2 = st.columns(2)
        
        with col1:
            if len(df_filtrado) > 1:
                fig, ax = plt.subplots(figsize=(10, 6))
                df_filtrado['type1'].value_counts().plot(kind='bar', ax=ax, color='skyblue')
                ax.set_title('Distribución por Tipo Principal')
                ax.set_xlabel('Tipo')
                ax.set_ylabel('Cantidad')
                plt.xticks(rotation=45)
                st.pyplot(fig)
        
        with col2:
            if len(df_filtrado) > 1:
                fig, ax = plt.subplots(figsize=(10, 6))
                df_filtrado['generation'].value_counts().sort_index().plot(kind='bar', ax=ax, color='lightgreen')
                ax.set_title('Distribución por Generación')
                ax.set_xlabel('Generación')
                ax.set_ylabel('Cantidad')
                st.pyplot(fig)
        
        csv = df_filtrado.to_csv(index=False)
        st.download_button(
            label="Descargar resultados como CSV",
            data=csv,
            file_name="pokemon_filtrados.csv",
            mime="text/csv"
        )
        
    else:
        st.warning("No se encontraron Pokémon con los criterios seleccionados. Intenta con filtros menos restrictivos.")

elif seccion == "Análisis Exploratorio":
    
    st.header("Análisis Exploratorio del Dataset Pokémon")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Pokémon", len(df_pokemon))
    
    with col2:
        st.metric("Pokémon Legendarios", df_pokemon['is_legendary'].sum())
    
    with col3:
        st.metric("Tipos Únicos", df_pokemon['type1'].nunique())
    
    with col4:
        st.metric("Generaciones", df_pokemon['generation'].nunique())
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Distribución por Tipo Principal")
        fig, ax = plt.subplots(figsize=(10, 6))
        df_pokemon['type1'].value_counts().head(10).plot(kind='bar', ax=ax, color='lightcoral')
        ax.set_title('Top 10 Tipos Principales')
        ax.set_xlabel('Tipo')
        ax.set_ylabel('Cantidad')
        plt.xticks(rotation=45)
        st.pyplot(fig)
    
    with col2:
        st.subheader("Distribución por Generación")
        fig, ax = plt.subplots(figsize=(10, 6))
        df_pokemon['generation'].value_counts().sort_index().plot(kind='bar', ax=ax, color='lightseagreen')
        ax.set_title('Pokémon por Generación')
        ax.set_xlabel('Generación')
        ax.set_ylabel('Cantidad')
        st.pyplot(fig)
    
    st.subheader("Comparación: Legendarios vs No Legendarios")
    
    metrics_to_compare = ['base_total', 'attack', 'defense', 'sp_attack', 'sp_defense', 'speed', 'hp']
    
    col1, col2 = st.columns(2)
    
    with col1:
        feature_comp = st.selectbox("Selecciona característica para comparar:", metrics_to_compare)
    
    with col2:
        st.write("Promedios:")
        avg_legendarios = df_pokemon[df_pokemon['is_legendary'] == 1][feature_comp].mean()
        avg_no_legendarios = df_pokemon[df_pokemon['is_legendary'] == 0][feature_comp].mean()
        st.write(f"- Legendarios: {avg_legendarios:.1f}")
        st.write(f"- No Legendarios: {avg_no_legendarios:.1f}")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    df_pokemon.boxplot(column=feature_comp, by='is_legendary', ax=ax)
    ax.set_title(f'Distribución de {feature_comp} por Categoría Legendaria')
    ax.set_xlabel('Es Legendario (0=No, 1=Si)')
    ax.set_ylabel(feature_comp)
    st.pyplot(fig)

st.markdown("---")
st.markdown(
    "Proyecto Pokémon Legendarios | "
    "Predicción usando Machine Learning | "
    f"Dataset: {len(df_pokemon)} Pokémon"
)
