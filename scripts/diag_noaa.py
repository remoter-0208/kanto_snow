import eccodes
import update as u   # ← 実際のファイル名に合わせる

init = u.noaa_latest()
print("init:", init)

yk = u.NAMES.index("横浜")
mae = u.NAMES.index("前橋")

for mem in (None, 1, 2, 3, 30):
    label = "AIGFS master" if mem is None else f"AIGEFS mem{mem:03d}"
    for f in (6, 12, 24, 36):
        url = u.noaa_url(init, f, mem)
        data = u.noaa_get(url, "sfc")

        for msg in u.grib_messages(data):
            gid = eccodes.codes_new_from_message(msg)
            try:
                if eccodes.codes_get(gid, "shortName") in ("2t", "unknown") \
                        or eccodes.codes_get(gid, "parameterNumber") == 0:
                    if f == 6:
                        print(label, "grid:",
                              eccodes.codes_get(gid, "Ni"),
                              eccodes.codes_get(gid, "Nj"),
                              eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"),
                              eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"),
                              "units:", eccodes.codes_get(gid, "units"))
            except Exception:
                pass
            finally:
                eccodes.codes_release(gid)

        for _, var, a, e, arr in u.decode(data):
            if var == "t":
                print(f"{label:16s} f{e:03d} 横浜={arr[yk]-273.15:6.2f}  前橋={arr[mae]-273.15:6.2f}")
