using System.IO;
using System.Text;
using UnityEditor.AssetImporters;
using UnityEngine;
using UnityEngine.Rendering;

namespace Orthea.Areas.Editor
{
    /// <summary>
    /// Imports the .omesh files written by art/hearthfield-ford/export_unity.py.
    ///
    /// Layout (little endian): "OMSH", uint32 version, uint32 vertexCount, uint32 submeshCount,
    /// then per submesh a uint16 name length, the UTF-8 material name and a uint32 index count,
    /// then all positions (float3), normals (float3), uvs (float2) and finally the indices (uint32).
    /// The exporter already converts Blender's Z-up axes to Unity's Y-up axes.
    /// </summary>
    [ScriptedImporter(1, "omesh")]
    public sealed class OMeshImporter : ScriptedImporter
    {
        public override void OnImportAsset(AssetImportContext ctx)
        {
            var name = Path.GetFileNameWithoutExtension(ctx.assetPath);
            using var reader = new BinaryReader(File.OpenRead(ctx.assetPath));
            if (Encoding.ASCII.GetString(reader.ReadBytes(4)) != "OMSH")
            {
                ctx.LogImportError($"{ctx.assetPath} is not an .omesh file");
                return;
            }
            var version = reader.ReadUInt32();
            if (version != 1)
            {
                ctx.LogImportError($"{ctx.assetPath} has unsupported .omesh version {version}");
                return;
            }
            var vertexCount = (int)reader.ReadUInt32();
            var submeshCount = (int)reader.ReadUInt32();
            var materialNames = new string[submeshCount];
            var indexCounts = new int[submeshCount];
            for (var s = 0; s < submeshCount; s++)
            {
                var len = reader.ReadUInt16();
                materialNames[s] = Encoding.UTF8.GetString(reader.ReadBytes(len));
                indexCounts[s] = (int)reader.ReadUInt32();
            }

            var positions = new Vector3[vertexCount];
            var normals = new Vector3[vertexCount];
            var uvs = new Vector2[vertexCount];
            for (var i = 0; i < vertexCount; i++)
                positions[i] = new Vector3(reader.ReadSingle(), reader.ReadSingle(), reader.ReadSingle());
            for (var i = 0; i < vertexCount; i++)
                normals[i] = new Vector3(reader.ReadSingle(), reader.ReadSingle(), reader.ReadSingle());
            for (var i = 0; i < vertexCount; i++)
                uvs[i] = new Vector2(reader.ReadSingle(), reader.ReadSingle());

            var mesh = new Mesh { name = name };
            mesh.indexFormat = vertexCount > 65000 ? IndexFormat.UInt32 : IndexFormat.UInt16;
            mesh.vertices = positions;
            mesh.normals = normals;
            mesh.uv = uvs;
            mesh.subMeshCount = submeshCount;
            for (var s = 0; s < submeshCount; s++)
            {
                var indices = new int[indexCounts[s]];
                for (var i = 0; i < indices.Length; i++)
                    indices[i] = (int)reader.ReadUInt32();
                mesh.SetTriangles(indices, s, false);
            }
            mesh.RecalculateBounds();
            mesh.RecalculateTangents();
            mesh.UploadMeshData(false);

            ctx.AddObjectToAsset("mesh", mesh);
            ctx.SetMainObject(mesh);
        }
    }
}
