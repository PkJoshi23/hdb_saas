"use client";

import "leaflet/dist/leaflet.css";
import L from "leaflet";
import { MapContainer, Marker, Polyline, Popup, TileLayer } from "react-leaflet";
import type { Amenity } from "@/lib/api";

// Standard Google-encoded polyline decoder (precision 5) - OneMap's routing API returns
// `route_geometry` in this exact format (its own docs point at Google's polyline-decoding
// page rather than describing a format of their own), so no OneMap-specific logic here.
function decodePolyline(encoded: string): [number, number][] {
  const points: [number, number][] = [];
  let index = 0;
  let lat = 0;
  let lon = 0;
  while (index < encoded.length) {
    let shift = 0;
    let result = 0;
    let byte: number;
    do {
      byte = encoded.charCodeAt(index++) - 63;
      result |= (byte & 0x1f) << shift;
      shift += 5;
    } while (byte >= 0x20);
    lat += result & 1 ? ~(result >> 1) : result >> 1;

    shift = 0;
    result = 0;
    do {
      byte = encoded.charCodeAt(index++) - 63;
      result |= (byte & 0x1f) << shift;
      shift += 5;
    } while (byte >= 0x20);
    lon += result & 1 ? ~(result >> 1) : result >> 1;

    points.push([lat * 1e-5, lon * 1e-5]);
  }
  return points;
}

// Confirmed directly against onemap.gov.sg/docs/maps/ (live network requests + its own
// TileJSON): public, no token needed. The attribution text is required by OneMap's Terms
// of Use and copied verbatim from that page - don't reword or drop it.
const TILE_URL = "https://www.onemap.gov.sg/maps/tiles/Default_HD/{z}/{x}/{y}.png";
const ATTRIBUTION =
  '<img src="https://www.onemap.gov.sg/web-assets/images/logo/om_logo.png" style="height:14px;width:14px;vertical-align:middle"/>' +
  ' <a href="https://www.onemap.gov.sg/" target="_blank" rel="noopener noreferrer">OneMap</a>' +
  ' &copy; contributors | <a href="https://www.sla.gov.sg/" target="_blank" rel="noopener noreferrer">Singapore Land Authority</a>';
const SINGAPORE_BOUNDS: L.LatLngBoundsExpression = [
  [1.16, 103.502],
  [1.56073, 104.11475],
];

function pinIcon(emoji: string, background: string) {
  return L.divIcon({
    html: `<div style="background:${background}" class="flatmap-pin">${emoji}</div>`,
    className: "flatmap-pin-wrap",
    iconSize: [30, 30],
    iconAnchor: [15, 15],
    popupAnchor: [0, -15],
  });
}

const FLAT_COLOR = "#b45309"; // ochre
const MRT_COLOR = "#2563eb"; // blue
const MALL_COLOR = "#7c3aed"; // purple
const SCHOOL_COLOR = "#059669"; // green

const FLAT_ICON = pinIcon("\u{1F3E0}", FLAT_COLOR); // house
const MRT_ICON = pinIcon("\u{1F687}", MRT_COLOR); // train
const MALL_ICON = pinIcon("\u{1F3EC}", MALL_COLOR); // department store
const SCHOOL_ICON = pinIcon("\u{1F3EB}", SCHOOL_COLOR); // school

function formatDistance(metres: number): string {
  return metres >= 1000 ? `${(metres / 1000).toFixed(1)} km` : `${Math.round(metres)} m`;
}

function formatDuration(seconds: number): string {
  return `${Math.max(1, Math.round(seconds / 60))} min walk`;
}

function AmenityMarker({ amenity, icon, color }: { amenity: Amenity; icon: L.DivIcon; color: string }) {
  return (
    <>
      <Marker position={[amenity.lat, amenity.lon]} icon={icon}>
        <Popup>
          {amenity.name} &middot; {formatDistance(amenity.distance_m)}
          {amenity.duration_s != null && <> &middot; {formatDuration(amenity.duration_s)}</>}
        </Popup>
      </Marker>
      {amenity.route_geometry && (
        <Polyline positions={decodePolyline(amenity.route_geometry)} pathOptions={{ color, weight: 3, opacity: 0.7 }} />
      )}
    </>
  );
}

type Props = {
  latitude: number;
  longitude: number;
  amenities: { mrt?: Amenity | null; mall?: Amenity | null; school?: Amenity | null };
};

export default function FlatMap({ latitude, longitude, amenities }: Props) {
  return (
    <div className="h-72 w-full overflow-hidden rounded-xl border border-black/10">
      <style>{`
        .flatmap-pin-wrap { background: transparent; border: none; }
        .flatmap-pin {
          width: 28px; height: 28px; border-radius: 9999px;
          display: flex; align-items: center; justify-content: center;
          font-size: 15px; box-shadow: 0 1px 4px rgba(0,0,0,0.4);
          border: 2px solid white;
        }
      `}</style>
      <MapContainer
        center={[latitude, longitude]}
        zoom={16}
        maxBounds={SINGAPORE_BOUNDS}
        minZoom={11}
        maxZoom={19}
        style={{ height: "100%", width: "100%" }}
      >
        <TileLayer url={TILE_URL} attribution={ATTRIBUTION} minZoom={11} maxZoom={19} />
        <Marker position={[latitude, longitude]} icon={FLAT_ICON}>
          <Popup>This flat</Popup>
        </Marker>
        {amenities.mrt && <AmenityMarker amenity={amenities.mrt} icon={MRT_ICON} color={MRT_COLOR} />}
        {amenities.mall && <AmenityMarker amenity={amenities.mall} icon={MALL_ICON} color={MALL_COLOR} />}
        {amenities.school && <AmenityMarker amenity={amenities.school} icon={SCHOOL_ICON} color={SCHOOL_COLOR} />}
      </MapContainer>
    </div>
  );
}
