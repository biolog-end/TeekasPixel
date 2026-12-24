package dev.teekaspixel.runner;

import dev.teekaspixel.runner.mixin.HorseVariantInvoker;
import java.util.Arrays;
import java.util.Locale;
import net.minecraft.client.world.ClientWorld;
import net.minecraft.entity.EntityType;
import net.minecraft.entity.VariantHolder;
import net.minecraft.entity.mob.AbstractPiglinEntity;
import net.minecraft.entity.mob.HoglinEntity;
import net.minecraft.entity.mob.MobEntity;
import net.minecraft.entity.passive.BatEntity;
import net.minecraft.entity.passive.CatEntity;
import net.minecraft.entity.passive.FrogEntity;
import net.minecraft.entity.passive.HorseColor;
import net.minecraft.entity.passive.HorseEntity;
import net.minecraft.entity.passive.HorseMarking;
import net.minecraft.entity.passive.PandaEntity;
import net.minecraft.entity.passive.SheepEntity;
import net.minecraft.entity.passive.VillagerEntity;
import net.minecraft.entity.passive.WolfEntity;
import net.minecraft.registry.Registries;
import net.minecraft.registry.RegistryKeys;
import net.minecraft.util.DyeColor;
import net.minecraft.util.Identifier;
import net.minecraft.util.StringIdentifiable;

/** Creates mobs with the vanilla looks named by the TeekasFigure exporter. */
final class Looks {
    private Looks() {
    }

    static MobEntity create(ClientWorld world, Show.Kind kind) {
        EntityType<?> type = EntityType.get(kind.entity()).orElseThrow(() -> new IllegalArgumentException("unknown mob " + kind.entity()));
        if (!(type.create(world) instanceof MobEntity mob)) {
            throw new IllegalArgumentException("not a mob: " + kind.entity());
        }

        if (!kind.look().isEmpty()) {
            applyLook(mob, kind.look());
        }
        if (mob instanceof SheepEntity sheep && !kind.dye().isEmpty()) {
            sheep.setColor(DyeColor.byName(kind.dye(), DyeColor.WHITE));
        }
        // They shake in the Overworld otherwise.
        if (mob instanceof AbstractPiglinEntity piglin) {
            piglin.setImmuneToZombification(true);
        } else if (mob instanceof HoglinEntity hoglin) {
            hoglin.setImmuneToZombification(true);
        } else if (mob instanceof BatEntity bat) {
            bat.setRoosting(false);
            bat.flyingAnimationState.start(0);
        }
        // Facing north, the way the exporter took its picture.
        mob.setYaw(Show.NORTH);
        mob.bodyYaw = Show.NORTH;
        mob.headYaw = Show.NORTH;
        mob.resetPosition();
        mob.prevBodyYaw = Show.NORTH;
        mob.prevHeadYaw = Show.NORTH;
        return mob;
    }

    @SuppressWarnings({"unchecked", "rawtypes"})
    private static void applyLook(MobEntity mob, String name) {
        Identifier id = Identifier.ofVanilla(name);
        if (mob instanceof HorseEntity horse) {
            for (HorseColor color : HorseColor.values()) {
                for (HorseMarking marking : HorseMarking.values()) {
                    String look = marking == HorseMarking.NONE ? color.asString() : color.asString() + "_" + marking.name().toLowerCase(Locale.ROOT);
                    if (look.equals(name)) {
                        ((HorseVariantInvoker)horse).teekaspixel$setHorseVariant(color, marking);
                    }
                }
            }
        } else if (mob instanceof VillagerEntity villager) {
            villager.setVillagerData(villager.getVillagerData().withType(Registries.VILLAGER_TYPE.get(id)));
        } else if (mob instanceof PandaEntity panda) {
            // A recessive gene shows only when both genes carry it.
            PandaEntity.Gene gene = Arrays.stream(PandaEntity.Gene.values()).filter(g -> g.asString().equals(name)).findFirst().orElseThrow();
            panda.setMainGene(gene);
            panda.setHiddenGene(gene);
        } else if (mob instanceof CatEntity cat) {
            cat.setVariant(Registries.CAT_VARIANT.getEntry(id).orElseThrow());
        } else if (mob instanceof FrogEntity frog) {
            frog.setVariant(Registries.FROG_VARIANT.getEntry(id).orElseThrow());
        } else if (mob instanceof WolfEntity wolf) {
            wolf.setVariant(mob.getWorld().getRegistryManager().get(RegistryKeys.WOLF_VARIANT).getEntry(id).orElseThrow());
        } else if (mob instanceof VariantHolder holder && holder.getVariant() instanceof Enum<?> current) {
            for (Object value : current.getDeclaringClass().getEnumConstants()) {
                if (((StringIdentifiable)value).asString().equals(name)) {
                    holder.setVariant(value);
                }
            }
        }
    }
}
