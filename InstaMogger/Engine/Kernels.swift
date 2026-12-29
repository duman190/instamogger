import CoreImage
import Dispatch

/// The per-pixel steps. Compiled on the device, so building the app needs no Metal toolchain.
enum Kernels {
    static let skinMask = color("skinMask", skinMaskSource)
    static let weigh = color("weigh", weighSource)
    static let weighScene = color("weighScene", weighSceneSource)
    static let texture = color("texture", textureSource)
    static let lines = general("lines", linesSource)
    static let pack = color("pack", packSource)
    static let compose = color("compose", composeSource)
    static let composeBaked = color("composeBaked", composeBakedSource)

    /// Compiles all Core Image kernels concurrently across CPU cores so first use never stalls sequentially.
    static func warmUp() {
        let tasks: [() -> Void] = [
            { _ = skinMask }, { _ = weigh }, { _ = weighScene }, { _ = texture },
            { _ = lines }, { _ = pack }, { _ = compose }, { _ = composeBaked },
        ]
        DispatchQueue.concurrentPerform(iterations: tasks.count) { tasks[$0]() }
    }

    private static func color(_ name: String, _ source: String) -> CIColorKernel {
        guard let kernel = general(name, source) as? CIColorKernel else { fatalError("\(name) isn't a color kernel") }
        return kernel
    }

    /// One source per kernel. Core Image takes two kernels from the same source with the same inputs for one and the
    /// same, and then runs whichever it compiled first.
    private static func general(_ name: String, _ source: String) -> CIKernel {
        do {
            guard let kernel = try CIKernel.kernels(withMetalString: shared + source).first else { fatalError("No kernel \(name)") }
            return kernel
        } catch {
            fatalError("The Core Image kernel \(name) doesn't compile: \(error)")
        }
    }

    private static let shared = """
    #include <CoreImage/CoreImage.h>
    using namespace metal;

    static float3 logColor(float3 c) { return log(max(c, 0.0f) + 0.02f); }
    static float luma(float3 c) { return dot(c, float3(0.23f, 0.69f, 0.08f)); }

    // Blood absorbs green and blue light but hardly any red. A pimple is therefore nearly invisible in the red
    // channel, while the shade between muscles is not, and a vein shows best there. So shape is read from red.
    static float shape(float3 band) { return dot(band, float3(0.72f, 0.28f, 0.0f)); }

    // Levels off near the limit: faint shading grows, strong edges don't turn into halos.
    static float levelOff(float x, float limit) { return limit * tanh(x / limit); }

    // 1 for faint detail, 0 for strong edges such as lips, brows and glasses.
    static float faint(float x, float size) { return exp(-(x * x) / (size * size)); }

    """

    /// r: body skin, g: face skin, b: person. Skin is what is close to the person's own skin color.
    private static let skinMaskSource = """
    [[ stitchable ]] float4 skinMask(coreimage::sample_t color, coreimage::sample_t person, coreimage::sample_t face,
                                     float2 mean, float3 inverse, float reach) {
        float3 l = logColor(color.rgb);
        float2 d = float2(l.r - l.g, l.g - l.b) - mean;
        float distance = d.x * d.x * inverse.x + 2.0f * d.x * d.y * inverse.y + d.y * d.y * inverse.z;
        float likely = 1.0f - smoothstep(reach, reach * 2.5f, distance);
        likely *= smoothstep(0.03f, 0.10f, luma(color.rgb));
        float inside = smoothstep(0.35f, 0.9f, person.r);
        float skin = likely * inside;
        return float4(skin * (1.0f - face.r), skin * face.r, inside, 1.0f);
    }
    """

    /// Blurring this and dividing by alpha blurs skin with skin only. No sky, shorts or necklace leaks in,
    /// which is what makes halos around a body.
    private static let weighSource = """
    [[ stitchable ]] float4 weigh(coreimage::sample_t color, coreimage::sample_t mask) {
        float w = clamp(mask.r + mask.g, 0.0f, 1.0f);
        return float4(color.rgb * w, w);
    }
    """

    /// The same for everything but people. Keeps a body from glowing onto the sky behind it.
    private static let weighSceneSource = """
    [[ stitchable ]] float4 weighScene(coreimage::sample_t color, coreimage::sample_t mask) {
        float w = 1.0f - smoothstep(0.0f, 0.12f, mask.b);
        return float4(color.rgb * w, w);
    }
    """

    /// How much fine texture there is: next to none on bare skin, a lot in body hair.
    private static let textureSource = """
    [[ stitchable ]] float4 texture(coreimage::sample_t b0, coreimage::sample_t b1) {
        if (b0.a < 0.02f || b1.a < 0.02f) { return float4(0.0f, 0.0f, 0.0f, 1.0f); }
        float t = abs(shape(logColor(b0.rgb / b0.a) - logColor(b1.rgb / b1.a))) * 8.0f;
        return float4(t, t, t, 1.0f);
    }
    """

    /// 1 where shading runs in a line (a vein, the edge of a muscle), 0 where it is a round spot.
    private static let linesSource = """
    [[ stitchable ]] float4 lines(coreimage::sampler blurred, float step, coreimage::destination dest) {
        float v[9];
        int i = 0;
        for (int y = -1; y <= 1; y++) {
            for (int x = -1; x <= 1; x++) {
                float4 s = blurred.sample(blurred.transform(dest.coord() + float2(x, y) * step));
                v[i++] = shape(logColor(s.rgb / max(s.a, 0.02f)));
            }
        }
        float xx = v[3] - 2.0f * v[4] + v[5];
        float yy = v[1] - 2.0f * v[4] + v[7];
        float xy = (v[0] + v[8] - v[2] - v[6]) * 0.25f;
        float middle = (xx + yy) * 0.5f;
        float spread = sqrt((xx - yy) * (xx - yy) * 0.25f + xy * xy);
        float strong = max(abs(middle + spread), abs(middle - spread));
        float weak = min(abs(middle + spread), abs(middle - spread));
        float line = (strong - weak) / (strong + weak + 0.004f);
        return float4(line, line, line, 1.0f);
    }
    """

    /// r: lines, g: hair, b: body skin away from its outline.
    private static let packSource = """
    [[ stitchable ]] float4 pack(coreimage::sample_t line, coreimage::sample_t rough, coreimage::sample_t core) {
        return float4(smoothstep(0.30f, 0.85f, line.r), smoothstep(0.10f, 0.30f, rough.r), core.r, 1.0f);
    }
    """

    /// b1...b4 are ever stronger blurs. What differs between two neighbors is the detail of one size:
    /// pores and hair | veins and spots | the gaps between muscles | whole muscle groups.
    private static let composeSource = """
    [[ stitchable ]] float4 compose(coreimage::sample_t photo, coreimage::sample_t mask, coreimage::sample_t traits,
                                    coreimage::sample_t b1, coreimage::sample_t b2,
                                    coreimage::sample_t b3, coreimage::sample_t b4,
                                    coreimage::sample_t s1, coreimage::sample_t s2,
                                    float4 settings, float2 sceneSettings, float3 skinShift, float2 skinMean) {
        // Gentle over most of the slider, strong only near its end.
        float definition = settings.x * (0.7f + 0.5f * settings.x * settings.x), shadows = settings.y, saturation = settings.z, clean = settings.w;
        float body = mask.r, face = mask.g;
        float skin = clamp(body + face, 0.0f, 1.0f);

        float3 l0 = logColor(photo.rgb);
        float3 l1 = mix(l0, logColor(b1.rgb / max(b1.a, 0.01f)), smoothstep(0.01f, 0.04f, b1.a));
        float3 l2 = mix(l1, logColor(b2.rgb / max(b2.a, 0.01f)), smoothstep(0.01f, 0.04f, b2.a));
        float3 l3 = mix(l2, logColor(b3.rgb / max(b3.a, 0.01f)), smoothstep(0.01f, 0.04f, b3.a));
        float3 l4 = mix(l3, logColor(b4.rgb / max(b4.a, 0.01f)), smoothstep(0.01f, 0.04f, b4.a));

        float3 fine = l0 - l1, vein = l1 - l2, gap = l2 - l3, form = l3 - l4;
        float fineShape = shape(fine), veinShape = shape(vein), gapShape = shape(gap), formShape = shape(form);

        float hair = traits.g, core = traits.b;
        // On a face a short line is more often a scratch or a cluster of spots than anything worth keeping.
        float line = traits.r * (1.0f - 0.6f * face);

        // Skin: keep the shape of each band and drop its color, so red spots and blotches go.
        float k = clean * skin;
        float3 newFine = mix(fine, float3(fineShape), k * 0.8f) * (1.0f - k * mix(0.15f, 0.45f, face) * faint(fineShape, 0.10f));
        float veinColor = length(vein - veinShape), gapColor = length(gap - gapShape);
        float3 newVein = mix(vein, float3(veinShape), k * 0.95f * faint(veinColor, 0.30f));
        float3 newGap = mix(gap, float3(gapShape), k * 0.75f * faint(gapColor, 0.16f));
        float3 newForm = mix(form, float3(formShape), k * 0.65f);

        // Round dark spots go too. Lines stay.
        newVein -= k * 0.75f * (1.0f - line) * veinShape * faint(veinShape, 0.16f);

        // Face: the same bands that carve muscles carve wrinkles and eye bags. Turn them down a little.
        float f = clean * face;
        newVein -= f * 0.35f * veinShape * faint(veinShape, 0.12f);
        newGap -= f * 0.25f * gapShape * faint(gapShape, 0.12f);

        // Hair is made of lines too, but it isn't muscle. Calm it.
        newVein -= k * body * hair * 0.45f * veinShape;
        newFine *= 1.0f - k * body * hair * 0.35f;

        // Body: raise the contrast that is there, most in the crisp small shading, less in the broad one.
        // The other way around looks airbrushed.
        float carve = 0.45f * fineShape * (1.0f - hair) * (1.0f - faint(fineShape, 0.020f))  // not grain
                    + levelOff(2.6f * veinShape * mix(0.35f, 1.0f, line) * (1.0f - 0.9f * hair), 0.10f)
                    + levelOff(0.52f * gapShape, 0.16f);
        carve *= carve > 0.0f ? 0.85f : 1.0f;
        carve *= faint(gapColor, 0.14f);  // not on nipples

        float3 l = l4 + newForm + newGap + newVein + newFine;
        // Lips and nipples aren't skin colored, but they sit in skin and must change with it.
        // So must deep shade, like an armpit, which is too dark to tell its color.
        float deep = mask.b * (1.0f - skin) * (1.0f - face) * (1.0f - smoothstep(0.10f, 0.22f, luma(photo.rgb)))
                   * smoothstep(0.50f, 0.75f, b4.a);
        float reddish = smoothstep(skinMean.x * 0.5f, skinMean.x * 0.9f, l0.r - l0.g);
        float around = max(k, clean * max(deep, mask.b * reddish * smoothstep(0.35f, 0.60f, b3.a)));
        l += skinShift * around;
        // Evens out a sunburned chest or a pale neck.
        l.r -= around * 0.40f * clamp(l4.r - l4.g - skinMean.x, -0.12f, 0.12f);
        l.b += around * 0.40f * clamp(l4.g - l4.b - skinMean.y, -0.12f, 0.12f);
        // Shade on skin is warmer than skin, not grayer: light that comes back out of it has lost blue and green.
        float3 warmth = float3(0.92f, 1.02f, 1.06f);
        l += definition * core * carve * (carve < 0.0f ? warmth : float3(1.0f));
        // Blue light turns lips and nipples lilac. A silver necklace, being gray, is left alone.
        float lilac = max(0.0f, skinMean.y + skinShift.y - skinShift.z - (l.g - l.b));
        l.b -= around * 0.80f * lilac * reddish;
        l -= definition * deep * 0.08f;

        // Scene: crisper rocks, trees and clouds. The faintest detail is left out, so a plain sky stays plain.
        // It fades out right beside a person, where outline and background mix.
        float scene = sceneSettings.x * (1.0f - smoothstep(0.0f, 0.12f, mask.b)) * smoothstep(0.50f, 0.85f, s2.a) * smoothstep(0.80f, 0.99f, s1.a);
        if (scene > 0.0f) {
            float y0 = luma(l0), y1 = luma(logColor(s1.rgb / s1.a)), y2 = luma(logColor(s2.rgb / s2.a));
            float small = y0 - y1, large = y1 - y2;
            l += scene * (levelOff(1.0f * small, 0.30f) * (1.0f - faint(small, 0.020f))
                        + levelOff(0.45f * large, 0.16f) * (1.0f - faint(large, 0.030f)));
        }

        // Warmth: trades blue for red over the whole photo at the same brightness.
        float3 warm = float3(0.10f, 0.0f, -0.16f);
        l += sceneSettings.y * (warm - luma(warm));
        float3 c = max(exp(l) - 0.02f, 0.0f);

        // Dark or light, as a curve that leaves black and white in place. The face follows only partly.
        float y = clamp(luma(c), 0.0f, 1.0f);
        float amount = shadows < 0.0f ? shadows * mix(1.0f, 0.5f, face) : shadows;
        float power = amount < 0.0f ? 1.0f - 0.75f * amount : 1.0f / (1.0f + 0.7f * amount);
        float target = pow(max(y, 1e-4f), power);
        c *= target / max(y, 1e-4f);

        // Color. Vivid lifts muted colors most and skin least, so skin doesn't turn orange.
        float gray = luma(c);
        float most = max(c.r, max(c.g, c.b)), least = min(c.r, min(c.g, c.b));
        float vivid = (most - least) / max(most, 0.05f);
        float gain = saturation < 0.0f ? 1.0f + saturation
                                       : 1.0f + saturation * 0.9f * (1.0f - 0.6f * vivid) * (1.0f - 0.45f * skin);
        c = gray + (c - gray) * gain;
        return float4(c, 1.0f);
    }
    """

    /// Fast 4-texture compose for baked previews: zero log/tanh/faint math per slider tick.
    private static let composeBakedSource = """
    [[ stitchable ]] float4 composeBaked(coreimage::sample_t base, coreimage::sample_t cleanLin,
                                         coreimage::sample_t defScene, coreimage::sample_t extra,
                                         float4 settings, float2 sceneSettings, float lilacTarget) {
        float definition = settings.x * (0.7f + 0.5f * settings.x * settings.x);
        float shadows = settings.y, saturation = settings.z, clean = settings.w;
        float face = base.a, skin = cleanLin.a;

        float3 l = base.rgb
                 + clean * cleanLin.rgb
                 + (clean * clean) * extra.rgb
                 + definition * defScene.rgb;
        float lilac = max(0.0f, lilacTarget - (l.g - l.b));
        l.b -= clean * extra.a * lilac;
        l += sceneSettings.x * defScene.a;

        float3 warm = float3(0.10f, 0.0f, -0.16f);
        l += sceneSettings.y * (warm - luma(warm));
        float3 c = max(exp(l) - 0.02f, 0.0f);

        float y = clamp(luma(c), 0.0f, 1.0f);
        float amount = shadows < 0.0f ? shadows * mix(1.0f, 0.5f, face) : shadows;
        float power = amount < 0.0f ? 1.0f - 0.75f * amount : 1.0f / (1.0f + 0.7f * amount);
        float target = pow(max(y, 1e-4f), power);
        c *= target / max(y, 1e-4f);

        float gray = luma(c);
        float most = max(c.r, max(c.g, c.b)), least = min(c.r, min(c.g, c.b));
        float vivid = (most - least) / max(most, 0.05f);
        float gain = saturation < 0.0f ? 1.0f + saturation
                                       : 1.0f + saturation * 0.9f * (1.0f - 0.6f * vivid) * (1.0f - 0.45f * skin);
        c = gray + (c - gray) * gain;
        return float4(c, 1.0f);
    }
    """
}
