"use strict";

const ETIQUETAS = {
  Manana: "Mañana",
  Tarde: "Tarde",
  Noche: "Noche",
  L1: "Línea 1",
  L2: "Línea 2",
  L3: "Línea 3",
  L4: "Línea 4",
};

const NOMBRES_VARIABLES = {
  linea_produccion: "Línea de producción",
  turno: "Turno",
  experiencia_operador: "Experiencia del operador",
  temperatura_c: "Temperatura",
  presion_bar: "Presión",
  velocidad_unidades_h: "Velocidad",
  humedad_pct: "Humedad",
  vibracion_mm_s: "Vibración",
  horas_operacion_maquina: "Horas de operación",
  dias_desde_mantenimiento: "Días desde mantenimiento",
};

const CAMPOS_NUMERICOS = [
  "temperatura_c",
  "presion_bar",
  "velocidad_unidades_h",
  "humedad_pct",
  "vibracion_mm_s",
  "horas_operacion_maquina",
  "dias_desde_mantenimiento",
];

const CAMPOS_CATEGORICOS = ["linea_produccion", "turno", "experiencia_operador"];

const formulario = document.getElementById("formulario");
const cajaError = document.getElementById("error");
const botonPredecir = document.getElementById("btn-predecir");

let infoModelo = null;

const porcentaje = (valor) => (valor * 100).toFixed(1) + "%";
const decimales = (valor) => Number(valor).toFixed(4);

async function pedirJson(url, opciones) {
  const respuesta = await fetch(url, opciones);
  let cuerpo = null;
  try {
    cuerpo = await respuesta.json();
  } catch (_) {
    cuerpo = null;
  }
  if (!respuesta.ok) {
    const error = new Error(mensajeDeError(cuerpo, respuesta.status));
    error.status = respuesta.status;
    throw error;
  }
  return cuerpo;
}

function mensajeDeError(cuerpo, status) {
  if (cuerpo && typeof cuerpo.detail === "string") return cuerpo.detail;
  if (cuerpo && Array.isArray(cuerpo.detail)) {
    return cuerpo.detail
      .map((d) => {
        const campo = d.loc ? d.loc[d.loc.length - 1] : "";
        return (NOMBRES_VARIABLES[campo] || campo) + ": " + d.msg;
      })
      .join(" · ");
  }
  return "La API respondió con el código " + status + ".";
}

function mostrarError(mensaje) {
  cajaError.textContent = mensaje;
  cajaError.hidden = false;
}

function limpiarError() {
  cajaError.hidden = true;
  cajaError.textContent = "";
  formulario.querySelectorAll(".invalido").forEach((el) => el.classList.remove("invalido"));
}

function llenarSelect(nombre, valores) {
  const select = formulario.elements[nombre];
  select.innerHTML = "";
  valores.forEach((valor) => {
    const opcion = document.createElement("option");
    opcion.value = valor;
    opcion.textContent = ETIQUETAS[valor] || valor;
    select.appendChild(opcion);
  });
}

function cargarEjemplo() {
  if (!infoModelo) return;
  Object.entries(infoModelo.ejemplo).forEach(([campo, valor]) => {
    if (formulario.elements[campo]) formulario.elements[campo].value = valor;
  });
  limpiarError();
}

function leerFormulario() {
  const datos = {};
  const problemas = [];

  CAMPOS_CATEGORICOS.forEach((campo) => {
    datos[campo] = formulario.elements[campo].value;
  });

  CAMPOS_NUMERICOS.forEach((campo) => {
    const entrada = formulario.elements[campo];
    const texto = entrada.value.trim();
    const valor = Number(texto);
    const rango = infoModelo ? infoModelo.rangos[campo] : null;

    if (texto === "" || !Number.isFinite(valor)) {
      entrada.classList.add("invalido");
      problemas.push(NOMBRES_VARIABLES[campo] + ": ingrese un número.");
    } else if (rango && (valor < rango.min || valor > rango.max)) {
      entrada.classList.add("invalido");
      problemas.push(
        NOMBRES_VARIABLES[campo] + ": debe estar entre " + rango.min + " y " + rango.max + "."
      );
    }
    datos[campo] = valor;
  });

  return { datos, problemas };
}

function mostrarResultado(resultado) {
  const esDefectuoso = resultado.prediccion === 1;
  const probabilidad = resultado.probabilidad_defecto;
  const umbral = resultado.umbral ?? 0.5;

  document.getElementById("resultado-vacio").hidden = true;
  document.getElementById("resultado-datos").hidden = false;

  const veredicto = document.getElementById("veredicto");
  veredicto.textContent = resultado.clasificacion;
  veredicto.className = "veredicto " + (esDefectuoso ? "defectuoso" : "conforme");

  document.getElementById("prob-valor").textContent =
    probabilidad === undefined ? "—" : porcentaje(probabilidad);

  const relleno = document.getElementById("medidor-relleno");
  relleno.style.width = (probabilidad === undefined ? 0 : probabilidad * 100) + "%";
  relleno.classList.toggle("alto", esDefectuoso);
  document.getElementById("medidor-umbral").style.left = umbral * 100 + "%";

  document.getElementById("recomendacion").textContent = esDefectuoso
    ? "Riesgo alto de defecto: conviene inspeccionar el lote y revisar las condiciones de la máquina antes de continuar."
    : "Las condiciones indican un producto conforme. Mantenga el control de calidad habitual.";

  document.getElementById("det-modelo").textContent = infoModelo
    ? infoModelo.modelo + " · " + infoModelo.tratamiento
    : "—";
  document.getElementById("det-version").textContent = resultado.version_modelo || "—";
  document.getElementById("det-umbral").textContent = porcentaje(umbral);
}

async function predecir(evento) {
  evento.preventDefault();
  limpiarError();

  const { datos, problemas } = leerFormulario();
  if (problemas.length) {
    mostrarError(problemas.join(" "));
    const primero = formulario.querySelector(".invalido");
    if (primero) primero.focus();
    return;
  }

  botonPredecir.disabled = true;
  botonPredecir.textContent = "Prediciendo…";

  try {
    const resultado = await pedirJson("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(datos),
    });
    mostrarResultado(resultado);
  } catch (error) {
    mostrarError(error.message || "No se pudo conectar con la API.");
  } finally {
    botonPredecir.disabled = false;
    botonPredecir.textContent = "Predecir";
  }
}

function pintarMetricas(info) {
  const m = info.metricas || {};
  const tarjetas = [
    ["Accuracy", m["Accuracy"]],
    ["Precision", m["Precision"]],
    ["Recall", m["Recall"]],
    ["F1-Score", m["F1-Score"]],
    ["ROC-AUC", m["ROC-AUC"]],
    ["PR-AUC", m["PR-AUC"]],
  ];

  const contenedor = document.getElementById("metricas");
  contenedor.innerHTML = "";
  tarjetas.forEach(([nombre, valor]) => {
    const div = document.createElement("div");
    div.className = "metrica";
    const etiqueta = document.createElement("span");
    etiqueta.textContent = nombre;
    const numero = document.createElement("strong");
    numero.textContent = valor === undefined ? "—" : decimales(valor);
    div.append(etiqueta, numero);
    contenedor.appendChild(div);
  });

  document.getElementById("modelo-descripcion").textContent =
    "Modelo seleccionado: " + info.modelo + " con tratamiento " + info.tratamiento +
    " (versión " + info.version_modelo + "). Métricas de la clase «defectuoso» sobre el 20% de prueba.";

  const cuerpo = document.querySelector("#tabla-comparacion tbody");
  cuerpo.innerHTML = "";
  (info.comparacion || []).forEach((fila) => {
    const tr = document.createElement("tr");
    if (fila.Modelo === info.modelo && fila.Tratamiento === info.tratamiento) {
      tr.className = "seleccionado";
    }
    [fila.Modelo, fila.Tratamiento].forEach((texto) => {
      const td = document.createElement("td");
      td.textContent = texto;
      tr.appendChild(td);
    });
    ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"].forEach((clave) => {
      const td = document.createElement("td");
      td.className = "num";
      td.textContent = decimales(fila[clave]);
      tr.appendChild(td);
    });
    cuerpo.appendChild(tr);
  });
}

async function cargarDrift() {
  const descripcion = document.getElementById("drift-descripcion");
  const tabla = document.getElementById("tabla-drift");

  try {
    const reporte = await pedirJson("/drift");
    const lote = reporte.lote_inferencia;
    const cuerpo = tabla.querySelector("tbody");
    cuerpo.innerHTML = "";

    Object.entries(lote.variables).forEach(([variable, info]) => {
      const tr = document.createElement("tr");

      const nombre = document.createElement("td");
      nombre.textContent = NOMBRES_VARIABLES[variable] || variable;

      const tipo = document.createElement("td");
      tipo.textContent = info.tipo === "numerica" ? "Numérica" : "Categórica";

      const psi = document.createElement("td");
      psi.className = "num";
      psi.textContent = decimales(info.psi);

      const estado = document.createElement("td");
      const etiqueta = document.createElement("span");
      const clase = info.estado === "estable" ? "estable" : info.estado === "revisar" ? "revisar" : "drift";
      etiqueta.className = "etiqueta " + clase;
      etiqueta.textContent = info.estado;
      estado.appendChild(etiqueta);

      tr.append(nombre, tipo, psi, estado);
      cuerpo.appendChild(tr);
    });

    tabla.hidden = false;
    descripcion.textContent =
      "Datos de entrenamiento (" + lote.filas_referencia.toLocaleString("es") +
      " filas) frente al lote de inferencia (" + lote.filas_actuales.toLocaleString("es") +
      " filas). Estado general: " + lote.estado_general + " (PSI máximo " + decimales(lote.psi_maximo) + ").";
  } catch (error) {
    descripcion.textContent =
      error.status === 404
        ? "Aún no se ha generado el reporte. Ejecute: python -m src.monitor"
        : "No se pudo cargar el reporte de drift.";
  }
}

async function iniciar() {
  const estado = document.getElementById("estado");
  const estadoTexto = document.getElementById("estado-texto");

  try {
    infoModelo = await pedirJson("/model-info");

    CAMPOS_CATEGORICOS.forEach((campo) => llenarSelect(campo, infoModelo.categorias[campo]));
    CAMPOS_NUMERICOS.forEach((campo) => {
      const rango = infoModelo.rangos[campo];
      formulario.elements[campo].min = rango.min;
      formulario.elements[campo].max = rango.max;
    });

    cargarEjemplo();
    pintarMetricas(infoModelo);

    estado.classList.add("ok");
    estadoTexto.textContent = "API en línea · modelo v" + infoModelo.version_modelo;
  } catch (error) {
    estado.classList.add("falla");
    estadoTexto.textContent = "API no disponible";
    document.getElementById("modelo-descripcion").textContent =
      "No se pudo cargar el modelo: " + (error.message || "error de conexión") + ".";
    botonPredecir.disabled = true;
  }

  cargarDrift();
}

formulario.addEventListener("submit", predecir);
document.getElementById("btn-ejemplo").addEventListener("click", cargarEjemplo);
iniciar();
